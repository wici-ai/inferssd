#!/usr/bin/env python3
"""Enforce the repository root layout, product ownership, and AI instruction file rules."""
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
DIRECTORIES = {"engine", "framework", "bench", "tests", "scripts", "docs", ".github"}
FILES = {
    ".clang-format", ".clang-tidy", ".dockerignore", ".editorconfig", ".gitattributes",
    ".gitignore", ".gitleaks.toml", ".gitleaksignore",
    "AGENTS.md", "CHANGELOG.md", "CMakeLists.txt", "CMakePresets.json", "LICENSE",
    "NOTICE", "README.md",
}
FORBIDDEN_AI_DIRS = {".agents", ".claude", ".codex", ".cursor"}
FORBIDDEN_AI_PREFIXES = (".github/instructions/",)
FORBIDDEN_AI_NAMES = {
    "agents.md",
    "agents.override.md",
    "claude.md",
    "claude.local.md",
    "copilot-instructions.md",
    ".cursorrules",
    ".windsurfrules",
}


def check_paths(tracked):
    errors = []
    for raw in sorted(tracked):
        path = raw.replace("\\", "/")
        first = path.split("/", 1)[0]
        if ("/" in path and first not in DIRECTORIES) or ("/" not in path and path not in FILES):
            errors.append("unexpected root item: " + path)
        # Native tests belong with their build; retained old commands are test fixtures only.
        if path.startswith("tests/") and pathlib.Path(path).suffix in {".c", ".cpp", ".cu"}:
            errors.append("native test outside engine/tests: " + path)
        if path.startswith(("framework/compat/", "engine/tools/adaptive/")):
            errors.append("unregistered legacy production adapter: " + path)
        # Only root AGENTS.md is allowed for contributor/agent instructions.
        if path != "AGENTS.md":
            parts_low = [p.lower() for p in path.split("/")]
            low = path.lower()
            if (any(d in FORBIDDEN_AI_DIRS for d in parts_low[:-1])
                    or low.startswith(FORBIDDEN_AI_PREFIXES)
                    or parts_low[-1] in FORBIDDEN_AI_NAMES):
                errors.append("forbidden AI instruction file (only root AGENTS.md is allowed): " + path)
    return sorted(set(errors))


def main():
    tracked = set(subprocess.check_output(
        ["git", "-C", str(ROOT), "ls-files"], text=True).splitlines())
    errors = check_paths(tracked)
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(f"Product layout passed: {len(tracked)} tracked files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
