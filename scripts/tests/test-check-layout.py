#!/usr/bin/env python3
"""Unit tests for scripts/ci/check-layout.py."""
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("check_layout", Path(__file__).resolve().parents[1] / "ci" / "check-layout.py")
check_layout = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_layout)


class CheckLayoutTests(unittest.TestCase):
    def test_allows_root_agents_and_github_community_files(self):
        errors = check_layout.check_paths([
            "AGENTS.md",
            "README.md",
            ".github/CONTRIBUTING.md",
            ".github/SECURITY.md",
            ".github/CODE_OF_CONDUCT.md",
            "docs/README.md",
        ])
        self.assertEqual(errors, [])

    def test_rejects_nested_and_tool_specific_ai_instruction_files(self):
        bad = [
            "CLAUDE.md",
            "docs/AGENTS.md",
            "engine/AGENTS.md",
            "engine/CLAUDE.md",
            "AGENTS.override.md",
            ".github/instructions/foo.md",
            "docs/.cursor/rules.md",
            ".agents/skills/x/SKILL.md",
            "framework/.claude/settings.json",
            "docs/.windsurfrules",
        ]
        errors = check_layout.check_paths(bad)
        for path in bad:
            self.assertTrue(any(path in err for err in errors), f"expected rejection for {path}: {errors}")

    def test_rejects_unexpected_root_and_native_tests_outside_engine(self):
        errors = check_layout.check_paths(["CONTRIBUTING.md", "tests/foo.cpp"])
        self.assertTrue(any("unexpected root item: CONTRIBUTING.md" in e for e in errors))
        self.assertTrue(any("native test outside engine/tests: tests/foo.cpp" in e for e in errors))


if __name__ == "__main__":
    unittest.main()
