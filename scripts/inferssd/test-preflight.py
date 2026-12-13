#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for scripts/inferssd/preflight.py."""
import importlib.util
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

SCRIPT = pathlib.Path(__file__).with_name("preflight.py")
SPEC = importlib.util.spec_from_file_location("preflight", SCRIPT)
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)


class PreflightTests(unittest.TestCase):
    def test_classify_area(self):
        cases = {
            "AGENTS.md": "repo",
            "docs/development/pr-verification.md": "docs",
            "scripts/inferssd/preflight.py": "scripts",
            ".github/workflows/ci.yml": "ci",
            "framework/src/inferssd/launch.py": "framework",
            "bench/stream_chat.py": "bench",
            "engine/ggml/src/ggml-cuda/ssd/foo.cu": "cuda",
            "engine/ggml/src/ggml-vulkan/bar.cpp": "vulkan",
            "engine/ggml/src/ggml-metal/baz.m": "metal",
            "engine/ggml/src/ggml-cpu/ssd/cpu-sink.cpp": "cpu",
            "engine/ggml/src/ggml-ssd/store.cpp": "ggml",
            "engine/tools/server/server.cpp": "server",
            "engine/src/models/deepseek4.cpp": "model",
            "engine/src/llama-kv-cells.h": "engine",
        }
        for path, expected in cases.items():
            with self.subTest(path=path):
                self.assertEqual(MOD.classify_area(path), expected)

    def test_resolve_base_prefers_requested(self):
        self.assertEqual(MOD.resolve_base("custom-base"), "custom-base")

    def test_resolve_base_fails_when_main_missing(self):
        with tempfile.TemporaryDirectory() as td:
            env = dict(
                os.environ,
                GIT_AUTHOR_NAME="test",
                GIT_AUTHOR_EMAIL="test@example.com",
                GIT_COMMITTER_NAME="test",
                GIT_COMMITTER_EMAIL="test@example.com",
            )
            subprocess.run(["git", "-C", td, "init", "-q", "-b", "feature"], check=True)
            p = pathlib.Path(td) / "a.txt"
            p.write_text("one\n", encoding="utf-8")
            subprocess.run(["git", "-C", td, "add", "a.txt"], check=True)
            subprocess.run(["git", "-C", td, "commit", "-q", "-m", "first"], env=env, check=True)
            p.write_text("one\ntwo\n", encoding="utf-8")
            subprocess.run(["git", "-C", td, "add", "a.txt"], check=True)
            subprocess.run(["git", "-C", td, "commit", "-q", "-m", "second"], env=env, check=True)
            with self.assertRaises(SystemExit) as ctx:
                MOD.resolve_base(None, repo_root=td)
            self.assertIn("--base", str(ctx.exception))

    def test_empty_and_option_like_titles_fail(self):
        for bad_title in ("", "--help"):
            with self.subTest(title=bad_title):
                p = subprocess.run(
                    [sys.executable, str(SCRIPT), "--base", "HEAD", f"--title={bad_title}"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                self.assertNotEqual(p.returncode, 0, p.stdout)
                self.assertIn("[FAIL] PR title", p.stdout)


if __name__ == "__main__":
    unittest.main()
