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
import tempfile
import threading
import time
import unittest
import unittest.mock

spec = importlib.util.spec_from_file_location(
    "verify_local", Path(__file__).resolve().parents[1] / "dev" / "verify-local.py"
)
verify_local = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verify_local)


def tool_chunks():
    def chunk(delta, finish=None):
        return {"id": "stream-1", "model": "local",
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

    return [chunk({"role": "assistant", "content": None}),
            chunk({"reasoning_content": "plan"}),
            chunk({"tool_calls": [{"id": "generated", "index": 0, "type": "function",
                                   "function": {"name": "lookup", "arguments": '{"key":'}}]}),
            chunk({"tool_calls": [{"index": 0, "function": {"arguments": '"A"}'}}]}),
            chunk({}, "tool_calls"),
            {"id": "stream-1", "model": "local", "choices": [],
             "usage": {"prompt_tokens": 9, "completion_tokens": 5, "total_tokens": 14,
                       "prompt_tokens_details": {"cached_tokens": 7}}}]


class VerifyLocalTests(unittest.TestCase):
    def test_focused_retry_requires_enabled_scenarios(self):
        for extra in (["unknown"], ["vision_prefix"], ["mtp_multiturn"],
                      ["chat_completions", "--mode", "compare"],
                      ["long_prompt", "--skip-e2e-scenario", "long_prompt"]):
            with self.subTest(extra=extra), contextlib.redirect_stderr(io.StringIO()) as err, \
                    self.assertRaises(SystemExit):
                verify_local.main(["--candidate-build", ".", "--model", "model", "--only-e2e-scenario", *extra])
            self.assertIn("--only-e2e-scenario requires", err.getvalue())

    def test_responses_stream_accepts_a_token_limit_only_where_a_turn_caps_its_output(self):
        def stream(terminal, status, reason):
            response = {"id": "resp-1", "status": status, "output": [
                {"type": "message", "id": "msg-1", "role": "assistant", "status": status,
                 "content": [{"type": "output_text", "text": "{\"a\":"}]}],
                "usage": {"input_tokens": 20, "output_tokens": 16, "total_tokens": 36}}
            if reason:
                response["incomplete_details"] = {"reason": reason}
            return [("response.created", {"type": "response.created", "response": {"id": "resp-1", "status": "in_progress"}}),
                    ("response.output_text.delta", {"type": "response.output_text.delta", "delta": "{\"a\":"}),
                    (terminal, {"type": terminal, "response": response})]
        cut = stream("response.incomplete", "incomplete", "max_output_tokens")
        self.assertEqual(verify_local._validate_responses_stream(cut, label="t", allow_token_limit=True)["status"], "incomplete")
        with self.assertRaisesRegex(RuntimeError, "after response.incomplete"):
            verify_local._validate_responses_stream(cut + [cut[-1]], label="t", allow_token_limit=True)
        with self.assertRaisesRegex(RuntimeError, "response.incomplete with status 'incomplete'"):
            verify_local._validate_responses_stream(cut, label="t")
        with self.assertRaisesRegex(RuntimeError, "incomplete reason 'time_limit'"):
            verify_local._validate_responses_stream(stream("response.incomplete", "incomplete", "time_limit"),
                                                    label="t", allow_token_limit=True)
        with self.assertRaisesRegex(RuntimeError, "json_schema structured output did not complete"):
            verify_local._validate_codex_schema_response(
                verify_local._validate_responses_stream(cut, label="t", allow_token_limit=True))
        done = stream("response.completed", "completed", None)
        self.assertEqual(verify_local._validate_responses_stream(done, label="t", allow_token_limit=True)["status"], "completed")

    def test_tool_stream_rejects_incomplete_mixed_and_miscounted_turns(self):
        def read(chunks, done=True):
            return verify_local._read_tool_call([("", c) for c in chunks], done)

        assistant, _ = read(tool_chunks())
        self.assertEqual(assistant["reasoning_content"], "plan")
        self.assertEqual(assistant["content"], "")
        chunks = tool_chunks()
        chunks[2]["choices"][0]["delta"]["tool_calls"][0]["function"]["name"] = "look"
        chunks[3]["choices"][0]["delta"]["tool_calls"][0]["function"]["name"] = "up"
        self.assertEqual(read(chunks)[0], assistant)
        with self.assertRaises(ValueError):
            read(tool_chunks(), False)
        for change in (lambda c: c.pop(4), lambda c: c.pop(),
                       lambda c: c[4]["choices"][0].update(finish_reason="length"),
                       lambda c: c[3]["choices"][0]["delta"]["tool_calls"][0].update(index=1),
                       lambda c: c[3]["choices"][0]["delta"]["tool_calls"][0]["function"].update(arguments='"B"}'),
                       lambda c: c[5]["usage"]["prompt_tokens_details"].update(cached_tokens=10)):
            chunks = tool_chunks()
            change(chunks)
            with self.subTest(chunks=chunks), self.assertRaises(ValueError):
                read(chunks)

    def test_tool_stream_does_not_repair_invalid_headers(self):
        for defect in ("missing type", "late id", "repeated name"):
            chunks = tool_chunks()
            first, second = [c["choices"][0]["delta"]["tool_calls"][0] for c in chunks[2:4]]
            if defect == "missing type":
                first.pop("type")
            elif defect == "late id":
                second["id"] = first.pop("id")
            else:
                second["function"]["name"] = "lookup"
            with self.subTest(defect=defect), self.assertRaises(ValueError):
                verify_local._read_tool_call([("", c) for c in chunks], True)

    def test_tool_result_turn_must_reuse_more_than_the_floor(self):
        catalog = {"data": [{"id": "local"}]}
        cfg = dict(base_url="unused", timeout=1, e2e_output_tokens=8, props={"model_alias": "local"})

        def run(cached, finish="length"):
            reply = {"choices": [{"message": {"content": ""}, "finish_reason": finish}],
                     "usage": {"prompt_tokens": 20, "completion_tokens": 3,
                               "prompt_tokens_details": {"cached_tokens": cached}}}
            with unittest.mock.patch.object(verify_local, "_http_get_json", return_value=(200, catalog)), \
                    unittest.mock.patch.object(verify_local, "_http_post_sse_events",
                                               return_value=([("", c) for c in tool_chunks()], True)) as first, \
                    unittest.mock.patch.object(verify_local, "_http_post_json", return_value=(200, reply)) as second:
                result = verify_local._e2e_chat_completions(cfg)
            sent, replay = first.call_args.args[2], second.call_args.args[2]
            self.assertEqual([m["role"] for m in sent["messages"]], ["user"])
            self.assertEqual(replay["messages"][:1], sent["messages"])
            self.assertEqual([m["role"] for m in replay["messages"][1:]], ["assistant", "tool"])
            for key in ("tools", "tool_choice", "parallel_tool_calls", "model", "temperature"):
                self.assertEqual(replay[key], sent[key])
            return result

        # The first request has 9 prompt tokens: the floor is 7 and reuse must exceed it.
        self.assertIn("reused 8 tok", run(8)["detail"])
        self.assertIn("reused 8 tok", run(8, finish="tool_calls")["detail"])
        with self.assertRaisesRegex(RuntimeError, "reused 7 of the first request's 9 tokens"):
            run(7)
        with self.assertRaisesRegex(ValueError, "malformed reply"):
            run(8, finish=None)

    def test_vision_reads_reuse_from_the_cache_counters(self):
        catalog = {"models": [{"name": "local", "capabilities": ["multimodal"]}]}
        cfg = dict(base_url="unused", timeout=1, e2e_output_tokens=8, props={"model_alias": "local"})

        def run(cached):
            # Whatever the model says of the images, even nothing, the counters decide.
            replies = [(200, {"choices": [{"message": {"content": ""}}],
                              "usage": {"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": n}}})
                       for n in cached]
            with unittest.mock.patch.object(verify_local, "_http_get_json", return_value=(200, catalog)), \
                    unittest.mock.patch.object(verify_local, "_http_post_json", side_effect=replies):
                return verify_local._e2e_vision_prefix(cfg)

        # The first image, the same image again, a changed image, then the text follow-up.
        self.assertEqual(run([5, 99, 5, 99])["changed_image_cached_tokens"], 5)
        for cached, error in (([5, 0, 0, 0], "same image request was prefilled again"),
                              ([5, 80, 5, 99], "same image request was prefilled again"),
                              ([5, 99, 99, 99], "changed image was counted as cached"),
                              ([5, 99, 5, 0], "follow-up prefilled the image turn again"),
                              ([5, 99, 5, 80], "follow-up prefilled the image turn again")):
            with self.subTest(cached=cached), self.assertRaisesRegex(RuntimeError, error):
                run(cached)
        catalog["models"][0]["capabilities"] = []
        with self.assertRaisesRegex(ValueError, "projector missing"):
            run([5, 99, 5, 99])

    def test_traces_verify_sha256_and_e2e_context(self):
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
        cc_long = verify_local._trace_turn(cc_trace, "turn3_long")
        self.assertGreaterEqual(len(cc_long["messages"]), 6)
        document = verify_local._long_document(cc_trace)  # the instructions, the system prompt and the eight source excerpts
        self.assertGreater(len(document), 175000)
        self.assertIn(cc_long["system"] if isinstance(cc_long.get("system"), str) else cc_long["messages"][1]["content"],
                      document)
        _, cx_trace, _ = verify_local.resolve_trace("codex_cli")
        self.assertEqual(cx_trace["endpoint"], "/v1/responses")
        self.assertIn("format", verify_local._trace_turn(cx_trace, "turn3_output_schema").get("text") or {})

        self.assertIsNone(verify_local.e2e_context_for())
        self.assertEqual(verify_local.e2e_context_for(90112), 90112)
        with self.assertRaises(ValueError):
            verify_local.e2e_context_for(0)
        for removed_flag in (["--long-prompt", "36k"], ["--base", "main"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
                verify_local.main(["--candidate-build", "/tmp/b", "--model", "/tmp/m", *removed_flag])
            self.assertEqual(cm.exception.code, 2)

        with tempfile.TemporaryDirectory() as td:
            tampered_dir = Path(td) / "scripts" / "dev" / "traces"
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

    def test_tiny_png_data_uri_is_valid_png(self):
        uri = verify_local._make_tiny_png_data_uri()
        self.assertTrue(uri.startswith("data:image/png;base64,"))
        raw = base64.b64decode(uri.split(",", 1)[1])
        self.assertTrue(raw.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertIn(b"IHDR", raw)
        self.assertIn(b"IEND", raw)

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

        d1 = verify_local.BENCH.extract_launch_decisions(base_strat)
        d2 = verify_local.BENCH.extract_launch_decisions(same_decision_new_notes)
        d3 = verify_local.BENCH.extract_launch_decisions(changed_threads)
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
            "doc_prompt_tokens": 62000,
            "doc_cached_tokens": 0,
            "doc_follow_up_cached": 61000,
            "count_tokens_enabled": True,
            "cc_stream_mode": "ok",
            "cx_stream_mode": "ok",
            "cancel_mode": "ok",
            "schema_mode": "ok",
            "draft_mode": "ok",
            "seen_anthropic_ua": False,
            "seen_codex_ua": False,
            "seen_vision": False,
            "seen_long_document": False,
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
                    self._send_json(200, {"model_alias": "local", "default_generation_settings": {"n_ctx": state["n_ctx"]}})
                    return
                if self.path == "/v1/models":
                    self._send_json(200, {"data": [{"id": "local"}],
                                          "models": [{"name": "local", "capabilities": ["multimodal"]}]})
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
                    if 4 <= len(msgs) < 6:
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

                    if is_turn2:
                        with state_lock:
                            state["cc_turn2_calls"] += 1
                            is_replay = state["cc_turn2_calls"] >= 2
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
                    if isinstance(msgs[0].get("content"), str) and len(msgs[0]["content"]) > 100000:
                        state["seen_long_document"] = True
                        prompt = state["doc_prompt_tokens"] + (30 if len(msgs) > 1 else 0)
                        if prompt > state["n_ctx"]:
                            return self._send_json(400, {"error": {"code": 400, "type": "exceed_context_size_error",
                                                                   "n_ctx": state["n_ctx"], "n_prompt_tokens": prompt}})
                        cached = state["doc_follow_up_cached"] if len(msgs) > 1 else state["doc_cached_tokens"]
                        self._send_json(200, {"model": "local", "choices": [
                            {"message": {"role": "assistant", "content": "files"}, "finish_reason": "length"}],
                            "usage": {"prompt_tokens": prompt, "completion_tokens": 2, "total_tokens": prompt + 2,
                                      "prompt_tokens_details": {"cached_tokens": cached}}})
                        return
                    if msgs[-1]["role"] == "tool":
                        # The first request counts as reused only when its call came back as it was generated
                        # and the request is otherwise the one that produced it.
                        ok = (msgs[-1]["tool_call_id"] == "generated" and msgs[-2]["reasoning_content"] == "plan"
                              and msgs[-2]["tool_calls"][0]["id"] == "generated" and not req["stream"]
                              and req.get("tool_choice") == "required" and req.get("parallel_tool_calls") is False)
                        usage = tool_chunks()[-1]["usage"]
                        usage["prompt_tokens_details"]["cached_tokens"] = 8 if ok else 0
                        self._send_json(200, {"model": "local", "usage": usage,
                                              "choices": [{"message": {"content": "anything"},
                                                           "finish_reason": "length"}]})
                        return
                    if req.get("tool_choice") == "required":
                        if req.get("parallel_tool_calls") is not False:
                            return self._send_json(400, {"error": "expected a single tool call"})
                        self._send_sse_payload(b"".join(f"data: {json.dumps(c)}\n\n".encode()
                                                       for c in tool_chunks()) + b"data: [DONE]\n\n")
                        return
                    cached = 0
                    for m in msgs:
                        if isinstance(m.get("content"), list):
                            if any(part.get("type") == "image_url" for part in m["content"]):
                                state["seen_vision"] = True
                                image = m["content"][0]["image_url"]["url"]
                                cached = 99 if image == state.get("last_image") else 5
                                state["last_image"] = image
                    timings = {"cache_n": 0, "predicted_n": 8}
                    if state["draft_mode"] == "ok":
                        timings["draft_n"] = 6
                        timings["draft_n_accepted"] = 4
                    resp = {
                        "choices": [{"message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": cached}},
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
            scenarios = res["scenarios"]
            self.assertEqual(
                set(scenarios),
                {
                    "claude_code_trace", "codex_cli_trace",
                    "concurrent_cancel_and_cache", "long_prompt",
                    "mtp_multiturn", "vision_prefix", "chat_completions",
                },
            )
            for name, info in scenarios.items():
                self.assertEqual(info["status"], "pass", f"{name} failed: {info}")
            self.assertTrue(state["seen_anthropic_ua"])
            self.assertTrue(state["seen_codex_ua"])
            self.assertTrue(state["seen_long_document"])
            self.assertTrue(state["seen_vision"])
            self.assertEqual(scenarios["claude_code_trace"]["turn2_cache_read_tokens"], 15200)
            self.assertEqual(scenarios["codex_cli_trace"]["turn2_cached_tokens"], 14100)
            self.assertEqual(scenarios["codex_cli_trace"]["schema_component"], "KV001")
            self.assertEqual(scenarios["concurrent_cancel_and_cache"]["claude_turn2_cached_tokens"], 16150)
            self.assertEqual(res["actual_n_ctx"], 131072)
            doc = scenarios["long_prompt"]
            self.assertEqual((doc["n_ctx"], doc["input_tokens"], doc["cached_tokens"], doc["uncached_tokens"],
                              doc["follow_up_cached_tokens"]), (131072, 62000, 0, 62000, 61000))
            self.assertEqual(scenarios["mtp_multiturn"]["turns"][0]["draft_n"], 6)
            self.assertEqual(scenarios["mtp_multiturn"]["turns"][0]["draft_n_accepted"], 4)
            md = verify_local.format_markdown_summary(e2e=res)
            self.assertIn("Phase 2: Candidate E2E Checks", md)
            self.assertNotIn("tier=", md)
            self.assertIn("`claude_code_trace` | PASS", md)
            self.assertIn("`codex_cli_trace` | PASS", md)
            self.assertIn("`concurrent_cancel_and_cache` | PASS", md)
            self.assertIn("`long_prompt` | PASS", md)

            focused = verify_local._run_e2e_session(dict(cfg, only_scenarios=["chat_completions"]))
            self.assertEqual(list(focused["scenarios"]), ["chat_completions"])
            self.assertEqual(focused["scenarios"]["chat_completions"]["status"], "pass")
            self.assertIn("focused retry", verify_local.format_markdown_summary(e2e=focused))

            # The release check runs the suite without the long prompt (--skip-e2e-scenario long_prompt), then the
            # long prompt alone on a server of its own (--only-e2e-scenario long_prompt) and reads it from the
            # report under "long_prompt": the document is sent exactly once, by the second run.
            self.assertIn("long_prompt", verify_local.E2E_SCENARIOS)
            state["seen_long_document"] = False
            state["cc_turn2_calls"] = 0
            state["last_abort_id"] = None
            regular = verify_local._run_e2e_session(dict(cfg, skip_scenarios=["long_prompt"], run_mtp=False,
                                                         run_vision=False))
            self.assertFalse(state["seen_long_document"])
            self.assertEqual(regular["scenarios"]["long_prompt"]["status"], "skipped")
            for name, info in regular["scenarios"].items():
                if name != "long_prompt":
                    self.assertEqual(info["status"], "pass", f"regular {name} failed: {info}")
            alone = verify_local._run_e2e_session(dict(cfg, only_scenarios=["long_prompt"], run_mtp=False,
                                                       run_vision=False))
            self.assertTrue(state["seen_long_document"])
            self.assertEqual(list(alone["scenarios"]), ["long_prompt"])
            self.assertEqual(alone["scenarios"]["long_prompt"]["status"], "pass")
            self.assertEqual(alone["scenarios"]["long_prompt"]["cached_tokens"], 0)

            # Default E2E session (no optional flags) includes the long document.
            state["cc_turn2_calls"] = 0
            state["last_abort_id"] = None
            res_default = verify_local._run_e2e_session(
                dict(cfg, run_mtp=False, run_vision=False)
            )
            self.assertEqual(
                set(res_default["scenarios"]),
                {"claude_code_trace", "codex_cli_trace", "concurrent_cancel_and_cache", "long_prompt", "chat_completions"},
            )
            for name, info in res_default["scenarios"].items():
                self.assertEqual(info["status"], "pass", f"default {name} failed: {info}")

            # Limit the protocol-specific failure cases below to their original traces and drafter.
            cfg["only_scenarios"] = ["claude_code_trace", "codex_cli_trace", "concurrent_cancel_and_cache",
                                     "long_prompt", "mtp_multiturn"]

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
                    state["cc_turn2_calls"] = 1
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

            # Long document negatives: a reused prefix (not a new conversation), too little to prefill at once, a
            # follow-up that prefills the document again, and a context too small (refused before, or by the server).
            only_doc = dict(cfg, only_scenarios=["long_prompt"], run_mtp=False, run_vision=False)
            for field, value, message in (("doc_cached_tokens", 20000, "not a new conversation"),
                                          ("doc_prompt_tokens", 30000, "uncached tokens"),
                                          ("doc_follow_up_cached", 100, "the follow-up reused 100")):
                with self.subTest(**{field: value}):
                    before = state[field]
                    state[field] = value
                    neg_doc = verify_local._run_e2e_session(only_doc)["scenarios"]["long_prompt"]
                    state[field] = before
                    self.assertEqual(neg_doc["status"], "fail")
                    self.assertIn(message, neg_doc["error"])
            for n_ctx, message in ((20000, "actual n_ctx=20000"), (40000, "actual n_ctx=40000 cannot hold the long")):
                with self.subTest(n_ctx=n_ctx):
                    state["n_ctx"] = n_ctx
                    neg_doc = verify_local._run_e2e_session(only_doc)["scenarios"]["long_prompt"]
                    self.assertEqual(neg_doc["status"], "fail")
                    self.assertIn(message, neg_doc["error"])
            state["n_ctx"] = 131072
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

    def test_memory_budget_reaches_every_launch(self):
        bench = verify_local.BENCH
        for args, budget in (([], 0), (["--memory-gib", "7.25"], 7 * 2**30 + 2**28)):
            with self.subTest(args=args), tempfile.TemporaryDirectory() as tmp, \
                    unittest.mock.patch.object(bench, "prepare_side_resources",
                                               return_value=(Path(tmp) / "resources.json", None)), \
                    unittest.mock.patch.object(bench, "side_python", return_value="python"), \
                    unittest.mock.patch.object(bench, "launch", return_value={"error": "mock launch"}) as launch, \
                    unittest.mock.patch.object(verify_local, "collect_run_metadata", return_value={}), \
                    contextlib.redirect_stdout(io.StringIO()):
                machine = Path(tmp) / "machine.json"
                machine.write_text("{}", encoding="utf-8")
                verify_local.main(["--base-build", "a", "--candidate-build", "b", "--model", "m.gguf",
                                   "--machine", str(machine), "--out", tmp, "--both-orders", *args])
                # Numeric pair, both default orders, then the candidate E2E server.
                self.assertEqual([call.kwargs["memory_budget"] for call in launch.call_args_list], [budget] * 7)
                report = json.loads((Path(tmp) / "verification.json").read_text(encoding="utf-8"))
                self.assertEqual(report["memory_budget_bytes"], budget or None)
                self.assertEqual(report["e2e"]["error"], "mock launch")

    def test_markdown_summary_sanitizes_error_rows(self):
        # Split synthetic personal-path fixtures so public-scan does not match this test file.
        home_dir = "/" + "home" + "/alice"
        users_dir = "/" + "Users" + "/bob"
        win_dir = "C:" + "\\Users" + "\\alice"
        raw_cmp_err = (
            f"candidate side failed: launch failed at {home_dir}/build/bin/inferssd-server | exit 1\n"
            "stderr: /tmp/run-42/server.log: bad flag"
        )
        raw_session_err = f"failed to open {win_dir}\\My Models\\m.gguf | permission denied\nsecond line"
        raw_scenario_err = f"POST /v1/messages failed | detail at {users_dir}/trace.json\ntraceback"
        md = verify_local.format_markdown_summary(
            comparisons={"default": {"error": raw_cmp_err}},
            e2e={"error": raw_session_err, "wall_s": 1.2},
        )
        for forbidden in (home_dir, "/tmp/run-42", win_dir, "My Models", "m.gguf", "stderr:", "second line"):
            self.assertNotIn(forbidden, md)
        self.assertIn("`<local-path>`", md)
        self.assertIn(r"\|", md)
        self.assertIn("(details in verification.json)", md)
        # Table rows stay single-line with the exact column count.
        data_rows = [line for line in md.splitlines() if line.startswith("| `")]
        self.assertEqual(len(data_rows), 2)
        self.assertEqual(data_rows[0].replace(r"\|", "").count("|"), 9)
        self.assertEqual(data_rows[1].replace(r"\|", "").count("|"), 5)

        md_scen = verify_local.format_markdown_summary(
            e2e={
                "wall_s": 2.0,
                "scenarios": {
                    "claude_code_trace": {"status": "fail", "elapsed_s": 0.5, "error": raw_scenario_err},
                },
            }
        )
        self.assertIn("/v1/messages", md_scen)
        self.assertNotIn(users_dir, md_scen)
        self.assertNotIn("traceback", md_scen)
        self.assertIn("`<local-path>`", md_scen)
        self.assertIn(r"\|", md_scen)

        # Custom mount points, words like `and` inside directory names, parentheses inside components,
        # spaces, quoted paths, and UNC shares must be redacted completely while preserving API
        # endpoints, URLs, outer punctuation, and trailing prose.
        path_cases = [
            (
                "resources descriptor not found: /Volumes/Work/fixture/resources.json",
                "resources descriptor not found: `<local-path>`",
            ),
            (
                "resources descriptor not found: /tmp/Project Files/fixture/resources.json",
                "resources descriptor not found: `<local-path>`",
            ),
            (
                "resources descriptor not found: /Volumes/Research and Dev/fixture/resources.json",
                "resources descriptor not found: `<local-path>`",
            ),
            (
                "resources descriptor not found: /Volumes/Build (Debug)/fixture/resources.json",
                "resources descriptor not found: `<local-path>`",
            ),
            (
                "resources descriptor not found: /Volumes/Research and Dev/Build (Debug)",
                "resources descriptor not found: `<local-path>`",
            ),
            (
                r"resources descriptor not found: C:\Program Files (x86)\My Workspace\fixture\resources.json",
                "resources descriptor not found: `<local-path>`",
            ),
            (
                r"resources descriptor not found: C:\Program Files (x86)/Research and Dev/fixture/resources.json",
                "resources descriptor not found: `<local-path>`",
            ),
            (
                r"resources descriptor not found: \\fileserver\Research and Dev\Build (Debug)\resources.json",
                "resources descriptor not found: `<local-path>`",
            ),
            (
                r"failed to open \\fileserver/share/fixture/resources.json | permission denied",
                r"failed to open `<local-path>` \| permission denied",
            ),
            (
                "failed to open file:///D:/resources.json | permission denied",
                r"failed to open `<local-path>` \| permission denied",
            ),
            (
                "failed to open file:///C:/Program Files (x86)/Project.dev Builds/resources.json",
                "failed to open `<local-path>`",
            ),
            (
                "failed to open /tmp/Project.dev Builds/fixture/resources.json | permission denied",
                r"failed to open `<local-path>` \| permission denied",
            ),
            (
                "failed to open /tmp/a.json with an I/O error",
                "failed to open `<local-path>` with an I/O error",
            ),
            (
                "failed to open /tmp/a.json with an I/O failure in loader.cpp",
                "failed to open `<local-path>` with an I/O failure in loader.cpp",
            ),
            (
                "server /props returned text/html instead of application/json",
                "server /props returned text/html instead of application/json",
            ),
            (
                "server /props sent text/html instead of application/json",
                "server /props sent text/html instead of application/json",
            ),
            (
                "failed to open /models and data/fixture/m.gguf | permission denied",
                r"failed to open `<local-path>` \| permission denied",
            ),
            (
                "failed to open /mnt/Project.dev for Testing/My Model.gguf | permission denied",
                r"failed to open `<local-path>` \| permission denied",
            ),
            (
                "failed to open /tmp/dir/resources for testing.json | permission denied",
                r"failed to open `<local-path>` \| permission denied",
            ),
            (
                "GET /props failed with I/O error",
                "GET /props failed with I/O error",
            ),
            (
                "GET /props returned HTTP/1.1 500",
                "GET /props returned HTTP/1.1 500",
            ),
            (
                "failed to open (/Volumes/Research and Dev/Build (Debug)/resources.json) (errno 2)",
                "failed to open (`<local-path>`) (errno 2)",
            ),
            (
                "failed to open '/Volumes/Research and Dev/my resources.json' for read/write",
                "failed to open '`<local-path>`' for read/write",
            ),
            (
                "POST http://127.0.0.1:8080/v1/chat/completions failed at /tmp/Project Files/my log.txt for read/write",
                "POST http://127.0.0.1:8080/v1/chat/completions failed at `<local-path>` for read/write",
            ),
            (
                "failed to open /tmp/a/b for read/write",
                "failed to open `<local-path>` for read/write",
            ),
            (
                "failed at /Volumes/Work/a.json (status 500/503)",
                "failed at `<local-path>` (status 500/503)",
            ),
            (
                "copy /Volumes/Research and Dev/a.json to /Volumes/Build (Debug)/b.json",
                "copy `<local-path>` to `<local-path>`",
            ),
            (
                "GET /props and POST /v1/messages/count_tokens failed on /data/My Drive/fixture.json",
                "GET /props and POST /v1/messages/count_tokens failed on `<local-path>`",
            ),
        ]
        for raw, expected in path_cases:
            with self.subTest(raw=raw):
                self.assertEqual(verify_local._format_markdown_error(raw), expected)

        # End-to-end check through run_e2e missing-descriptor errors: full path stays in result
        # dict (for verification.json), while rendered Markdown session row redacts the whole path.
        with tempfile.TemporaryDirectory() as td:
            for missing_desc in (
                Path(td) / "Research and Dev" / "fixture" / "resources.json",
                Path(td) / "Build (Debug)" / "fixture" / "resources.json",
                Path(td) / "Project.dev Builds" / "fixture" / "resources.json",
                Path(td) / "resources for testing.json",
            ):
                with self.subTest(missing_desc=str(missing_desc)):
                    res = verify_local.run_e2e(
                        build_dir=Path(td),
                        framework_src=verify_local.ROOT / "framework" / "src",
                        model_path=Path(td) / "m.gguf",
                        machine_path=Path(td) / "machine.json",
                        trace_paths={},
                        e2e_context=None,
                        e2e_output_tokens=64,
                        port=0,
                        out_dir=Path(td) / "out",
                        extra_sets=(),
                        timeout=60,
                        drop_cache=False,
                        explicit_resources=missing_desc,
                    )
                    self.assertEqual(res["error"], f"resources descriptor not found: {missing_desc.resolve()}")
                    rendered = verify_local.format_markdown_summary(e2e=res)
                    rows = [line for line in rendered.splitlines() if line.startswith("| `session`")]
                    self.assertEqual(rows, ["| `session` | FAIL | - | resources descriptor not found: `<local-path>` |"])

        # Launcher model-query error rows: spaced top-level mounts (including names starting with
        # route words like `/Models`), spaced filenames, and directories containing prose words or
        # extension-like prefixes must be redacted completely while keeping raw errors intact.
        for model_path in (
            "/Model Store/fixture/m.gguf",
            "/Models Backup/fixture/m.gguf",
            "/Models with Spaces/Failed Runs/m.gguf",
            "/mnt/Models with Spaces/m.gguf",
            "/mnt/Models with Spaces/fixture/m.gguf",
            "/mnt/Models with Long Names/My Model.gguf",
            "/mnt/Models with Long Names/my model with spaces.gguf",
            "/mnt/Project.dev for Testing/fixture/m.gguf",
            "/mnt/Project.dev for Testing/Failed Runs/m.gguf",
        ):
            with self.subTest(model_path=model_path):
                raw_err = f"inferssd: the engine cannot read the model {model_path}: invalid header"
                e2e_err = {"error": raw_err}
                rendered_model = verify_local.format_markdown_summary(e2e=e2e_err)
                self.assertEqual(e2e_err["error"], raw_err)
                rows = [line for line in rendered_model.splitlines() if line.startswith("| `session`")]
                self.assertEqual(
                    rows,
                    ["| `session` | FAIL | - | inferssd: the engine cannot read the model `<local-path>`: invalid header |"],
                )

        # Repeated model path echoed inside engine stderr reason must also be redacted.
        repeated_model = "/Models with Spaces/Failed Runs/m.gguf"
        raw_repeated = f"inferssd: the engine cannot read the model {repeated_model}: {repeated_model}: key not found"
        e2e_rep = {"error": raw_repeated}
        rendered_rep = verify_local.format_markdown_summary(e2e=e2e_rep)
        self.assertEqual(e2e_rep["error"], raw_repeated)
        rows = [line for line in rendered_rep.splitlines() if line.startswith("| `session`")]
        self.assertEqual(
            rows,
            [
                "| `session` | FAIL | - | "
                "inferssd: the engine cannot read the model `<local-path>`: `<local-path>`: key not found |"
            ],
        )

        # Rendered scenario cells preserve single-segment routes and completed-filename suffixes
        # even when diagnostic prose contains slashes or filenames.
        for scen_err, expected_cell in (
            ("GET /props failed with I/O error", "GET /props failed with I/O error"),
            ("GET /props returned HTTP/1.1 500", "GET /props returned HTTP/1.1 500"),
            (
                "server /props returned text/html instead of application/json",
                "server /props returned text/html instead of application/json",
            ),
            (
                "server /props sent text/html instead of application/json",
                "server /props sent text/html instead of application/json",
            ),
            (
                "failed to open /models and data/fixture/m.gguf | permission denied",
                r"failed to open `<local-path>` \| permission denied",
            ),
            (
                "failed to open /mnt/Project.dev for Testing/My Model.gguf | permission denied",
                r"failed to open `<local-path>` \| permission denied",
            ),
            (
                "failed to open /mnt/Project.dev for Testing/resources for testing.json | permission denied",
                r"failed to open `<local-path>` \| permission denied",
            ),
            (
                "failed to open /Disk Image/resources.json | permission denied",
                r"failed to open `<local-path>` \| permission denied",
            ),
            (
                "failed to open /Disk image/my model.gguf | permission denied",
                r"failed to open `<local-path>` \| permission denied",
            ),
            (
                "failed to open /mnt/My llama.cpp with CUDA/My Model.gguf | permission denied",
                r"failed to open `<local-path>` \| permission denied",
            ),
            (
                "failed to open /tmp/Hardware Fault Detection.gguf | permission denied",
                r"failed to open `<local-path>` \| permission denied",
            ),
            (
                "failed to open /tmp/messages sent today.json | permission denied",
                r"failed to open `<local-path>` \| permission denied",
            ),
            (
                "failed to open /tmp/last failed run.log | permission denied",
                r"failed to open `<local-path>` \| permission denied",
            ),
            (
                "failed to open /mnt/llama.cpp for Windows/fixture/m.gguf | permission denied",
                r"failed to open `<local-path>` \| permission denied",
            ),
            (
                "failed to open /tmp/file permission errors.log | permission denied",
                r"failed to open `<local-path>` \| permission denied",
            ),
            (
                "loading /tmp/models failed to find weights.bin",
                "loading `<local-path>` failed to find weights.bin",
            ),
            (
                "loading /tmp/models denied access to weights.bin",
                "loading `<local-path>` denied access to weights.bin",
            ),
            (
                "/props responded HTTP/1.1 500",
                "/props responded HTTP/1.1 500",
            ),
            (
                "/props gave text/html instead of application/json",
                "/props gave text/html instead of application/json",
            ),
            (
                "/props gave application/problem+json instead of application/json",
                "/props gave application/problem+json instead of application/json",
            ),
            (
                "failed to open /tmp/a.json with an I/O error",
                "failed to open `<local-path>` with an I/O error",
            ),
            (
                "failed to open /tmp/a.json with an I/O failure in loader.cpp",
                "failed to open `<local-path>` with an I/O failure in loader.cpp",
            ),
            (
                "failed to open /tmp/a.json with an I/O problem reading weights.bin",
                "failed to open `<local-path>` with an I/O problem reading weights.bin",
            ),
            (
                "failed to open /tmp/a.json with a header/data mismatch in weights.bin",
                "failed to open `<local-path>` with a header/data mismatch in weights.bin",
            ),
            (
                "failed to open /tmp/my data.json with a header/data mismatch in weights.bin",
                "failed to open `<local-path>` with a header/data mismatch in weights.bin",
            ),
            (
                "checking /tmp/a.json for a header/data mismatch in weights.bin",
                "checking `<local-path>` for a header/data mismatch in weights.bin",
            ),
        ):
            with self.subTest(scen_err=scen_err):
                rendered_route = verify_local.format_markdown_summary(
                    e2e={
                        "wall_s": 1.0,
                        "scenarios": {"route_probe": {"status": "fail", "elapsed_s": 0.1, "error": scen_err}},
                    }
                )
                rows = [line for line in rendered_route.splitlines() if line.startswith("| `route_probe`")]
                self.assertEqual(rows, [f"| `route_probe` | FAIL | 0.1 | {expected_cell} |"])

        # Truncation must not split an inline `<local-path>` code span in half.
        long_err = ("x" * 150) + " /Volumes/Work/fixture/resources.json tail"
        formatted_long = verify_local._format_markdown_error(long_err)
        self.assertEqual(formatted_long.count("`") % 2, 0)
        self.assertNotIn("/Volumes/Work", formatted_long)
        self.assertIn("(details in verification.json)", formatted_long)

    def test_invalid_memory_budget_stops_before_profiling(self):
        for value in ("0", "-1", "1e-10", "nan", "inf", "1e300"):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as tmp, \
                    unittest.mock.patch.object(verify_local, "ensure_machine_profile",
                                               side_effect=AssertionError("unexpected profiling")), \
                    self.assertRaisesRegex(SystemExit, "--memory-gib must be"):
                verify_local.main(["--candidate-build", "b", "--model", "m.gguf", "--out", tmp, "--memory-gib", value])


if __name__ == "__main__":
    unittest.main()
