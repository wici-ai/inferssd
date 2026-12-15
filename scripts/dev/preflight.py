#!/usr/bin/env python3
"""Run local pre-PR checks matching InferSSD's repository, lint, and Python CI gates."""

import argparse
import collections
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM_SNAPSHOT = "8884f8314ce8ea96d62cd602b6bbf7fc25758a09"

# Fast repository script unit tests (excluding test-preflight.py to avoid recursion).
SCRIPT_TESTS = (
    "scripts/tests/test-layering.py",
    "scripts/tests/test-check-layout.py",
    "scripts/tests/test-check-native.py",
    "scripts/tests/test-verify-local.py",
    "scripts/tests/test-public-scan.py",
    "scripts/tests/test-check-pr-title.py",
    "scripts/tests/test-triage.py",
    "scripts/tests/test-require-release-check.py",
)


def git(*args, check=True, repo_root=None):
    return subprocess.run(
        ["git", "-C", str(repo_root or ROOT), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=check,
    )


def resolve_base(explicit, repo_root=None):
    if explicit:
        return explicit
    for ref in ("origin/main", "main"):
        if git("rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}", check=False, repo_root=repo_root).returncode == 0:
            return ref
    raise SystemExit(
        "Could not resolve base branch (tried 'origin/main' and 'main'). "
        "Fetch main or pass --base <ref> so earlier commits are not skipped."
    )


def classify_area(path):
    parts = path.split("/")
    top = parts[0]
    if top == "engine":
        if path.startswith("engine/ggml/src/ggml-cuda/"):
            return "cuda"
        if path.startswith("engine/ggml/src/ggml-hip/"):
            return "rocm"
        if path.startswith("engine/ggml/src/ggml-vulkan/"):
            return "vulkan"
        if path.startswith("engine/ggml/src/ggml-metal/"):
            return "metal"
        if path.startswith("engine/ggml/src/ggml-cpu/"):
            return "cpu"
        if path.startswith("engine/ggml/"):
            return "ggml"
        if path.startswith("engine/tools/server/"):
            return "server"
        if path.startswith("engine/src/models/"):
            return "model"
        return "engine"
    if top in ("framework", "bench", "docs", "scripts", "tests"):
        return top
    if top == ".github":
        return "ci"
    return "repo"


def summarize_scope(base):
    numstat = git("diff", "--numstat", f"{base}...HEAD", check=False)
    if numstat.returncode != 0:
        return None
    areas = collections.Counter()
    files = 0
    added = 0
    deleted = 0
    for line in numstat.stdout.splitlines():
        cols = line.split("\t")
        if len(cols) < 3:
            continue
        files += 1
        if cols[0].isdigit():
            added += int(cols[0])
        if cols[1].isdigit():
            deleted += int(cols[1])
        areas[classify_area(cols[2])] += 1
    return {"files": files, "added": added, "deleted": deleted, "areas": dict(areas.most_common())}


def run_step(name, cmd, *, show_pass_output=False, env=None):
    p = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    ok = p.returncode == 0
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name}")
    output = p.stdout.strip()
    if output and (not ok or show_pass_output):
        for line in output.splitlines()[-20:]:
            print(f"       {line}")
    return ok


def pytest_env():
    env = dict(os.environ)
    fw_src = str(ROOT / "framework" / "src")
    prev = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{fw_src}{os.pathsep}{prev}" if prev else fw_src
    return env


def scan_uncommitted_diff():
    """Scan uncommitted working-tree and staged added lines with public-scan.py --text."""
    diffs = []
    for args in (("diff", "--no-color", "-U0"), ("diff", "--cached", "--no-color", "-U0")):
        res = git(*args, check=False)
        if res.returncode == 0 and res.stdout:
            for line in res.stdout.splitlines():
                if line.startswith("+") and not line.startswith("+++"):
                    diffs.append(line[1:])
    if not diffs:
        return True
    with tempfile.NamedTemporaryFile("w", suffix=".txt", encoding="utf-8", delete=False) as tmp:
        tmp.write("\n".join(diffs) + "\n")
        tmp_path = tmp.name
    try:
        return run_step(
            "Public content scan (uncommitted edits)",
            [sys.executable, "scripts/ci/public-scan.py", "--text", tmp_path],
            show_pass_output=True,
        )
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def check_inferssd_installed():
    probe = subprocess.run(
        [sys.executable, "-c", "import importlib.metadata; importlib.metadata.distribution('inferssd')"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if probe.returncode != 0:
        print(
            "[WARN] Package 'inferssd' is not installed in this Python environment; "
            "run 'python3 -m pip install -e ./framework' (or './framework') so metadata and isolated-worker tests pass."
        )


def run_python_suite():
    """Run the full Hosted CI python-check suite (ruff, mypy, pytest)."""
    ok = True
    check_inferssd_installed()
    ruff = shutil.which("ruff")
    mypy = shutil.which("mypy")
    if ruff:
        ok &= run_step(
            "Ruff (adaptive fixtures)",
            [ruff, "check", "--config", "framework/tests/fixtures/adaptive/ruff.toml",
             "framework/tests/compat", "framework/tests/fixtures/adaptive"],
        )
        ok &= run_step("Ruff (bench)", [ruff, "check", "--isolated", "--select", "F", "bench"])
        ok &= run_step("Ruff (framework)", [ruff, "check", "framework"])
        ok &= run_step("Ruff format (framework)", [ruff, "format", "--check", "framework"])
        ok &= run_step(
            "Ruff (Mac measurement)",
            [ruff, "check", "--isolated", "--select", "F",
             "bench/macos/measure.py", "bench/macos/measurement_images.py",
             "tests/integration/test-macos-measurement.py",
             "tests/integration/test-macos-measurement-images.py"],
        )
    else:
        print("[FAIL] Ruff: 'ruff' not found in PATH (install via pip install ruff)")
        ok = False

    if mypy:
        ok &= run_step(
            "Mypy (framework/src)",
            [mypy, "--config-file", "framework/pyproject.toml", "framework/src"],
        )
    else:
        print("[FAIL] Mypy: 'mypy' not found in PATH (install via pip install mypy)")
        ok = False

    test_paths = ["framework/tests"] if os.name == "nt" else [
        "bench/tests",
        "framework/tests",
        "tests/integration/test-macos-measurement.py",
        "tests/integration/test-macos-measurement-images.py",
    ]
    ok &= run_step("Python tests (pytest)", [sys.executable, "-m", "pytest", "-q", *test_paths], env=pytest_env())
    return ok


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", help="Base ref to diff against (default: origin/main or main)")
    parser.add_argument("--title", help="Proposed PR title to validate with scripts/ci/check-pr-title.py")
    parser.add_argument("--python", action="store_true",
                        help="Run the full Python CI suite (ruff, ruff format, mypy, pytest)")
    parser.add_argument("--tests", action="store_true",
                        help="Also run Python framework (and POSIX bench) pytest suites")
    parser.add_argument("--shellcheck", action="store_true",
                        help="Also run shellcheck on tracked shell gate scripts if installed")
    parser.add_argument("--gitleaks", action="store_true",
                        help="Also run gitleaks on <base>..HEAD if installed")
    parser.add_argument("--no-script-tests", action="store_true",
                        help="Skip the fast repository script unit tests")
    args = parser.parse_args(argv)

    base = resolve_base(args.base)
    branch = git("branch", "--show-current", check=False).stdout.strip()
    has_upstream = git("cat-file", "-e", f"{UPSTREAM_SNAPSHOT}^{{commit}}", check=False).returncode == 0

    all_ok = True
    all_ok &= run_step("Diff whitespace (working tree)", ["git", "diff", "--check"])
    all_ok &= run_step("Diff whitespace (staged)", ["git", "diff", "--cached", "--check"])
    all_ok &= run_step(f"Diff whitespace ({base}...HEAD)", ["git", "diff", "--check", f"{base}...HEAD"])

    if args.title is not None:
        all_ok &= run_step("PR title", [sys.executable, "scripts/ci/check-pr-title.py", "--", args.title],
                           show_pass_output=True)

    all_ok &= run_step("Repository layout", [sys.executable, "scripts/ci/check-layout.py"],
                       show_pass_output=True)
    all_ok &= run_step("Module layering", [sys.executable, "scripts/ci/check-layering.py"],
                       show_pass_output=True)

    scan_cmd = [sys.executable, "scripts/ci/public-scan.py"]
    if has_upstream:
        scan_cmd += ["--skip", UPSTREAM_SNAPSHOT]
    if branch:
        scan_cmd += ["--ref", branch]
    scan_cmd.append(f"{base}..HEAD")
    all_ok &= run_step("Public content scan", scan_cmd, show_pass_output=True)
    all_ok &= scan_uncommitted_diff()

    if not args.no_script_tests:
        for script_test in SCRIPT_TESTS:
            if (ROOT / script_test).is_file():
                all_ok &= run_step(f"Script test ({script_test})", [sys.executable, script_test])

    if args.shellcheck:
        if shutil.which("shellcheck"):
            all_ok &= run_step("Shellcheck", ["shellcheck", "scripts/dev/upstream-snapshot.sh", "bench/device/gate.sh"])
        else:
            print("[WARN] Shellcheck: shellcheck not found in PATH (skipped)")

    if args.gitleaks:
        if shutil.which("gitleaks"):
            all_ok &= run_step("Secret scan (gitleaks)", ["gitleaks", "git", f"--log-opts={base}..HEAD"])
        else:
            print("[WARN] Secret scan (gitleaks): gitleaks not found in PATH (skipped)")

    if args.python:
        all_ok &= run_python_suite()
    elif args.tests:
        test_paths = ["framework/tests"] if os.name == "nt" else ["bench/tests", "framework/tests"]
        all_ok &= run_step("Python tests", [sys.executable, "-m", "pytest", "-q", *test_paths], env=pytest_env())

    scope = summarize_scope(base)
    if scope:
        area_str = ", ".join(f"{k}({v})" for k, v in scope["areas"].items()) or "none"
        print(f"[INFO] Diff scope vs {base}: {scope['files']} file(s), +{scope['added']}/-{scope['deleted']} lines; areas: {area_str}")

    if not all_ok:
        print("Preflight failed. Fix blocking checks above before marking the PR ready (see AGENTS.md).", file=sys.stderr)
        return 1
    print("Preflight passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
