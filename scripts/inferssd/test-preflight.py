#!/usr/bin/env python3
"""Unit tests for scripts/inferssd/preflight.py."""
import importlib.util
import pathlib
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


if __name__ == "__main__":
    unittest.main()
