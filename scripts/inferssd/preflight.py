#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run local pre-PR checks aligned with AGENTS.md before opening or marking a PR ready."""
import argparse
import collections
import os
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
UPSTREAM_SNAPSHOT = "8884f8314ce8ea96d62cd602b6bbf7fc25758a09"


def git(*args, check=True, repo_root=None):
    return subprocess.run(
        ["git", "-C", str(repo_root or ROOT), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=check,
    )


def resolve_base(requested, repo_root=None):
    if requested:
        return requested
    for ref in ("origin/main", "main"):
        if git("rev-parse", "--verify", "--quiet", ref, check=False, repo_root=repo_root).returncode == 0:
            return ref
    raise SystemExit(
        "Preflight error: could not resolve default base ref ('origin/main' or 'main'). "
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


def run_step(name, cmd):
    p = subprocess.run(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    ok = p.returncode == 0
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name}")
    output = p.stdout.strip()
    if output and (not ok or name in ("PR title", "Repository layout", "Module layering", "Public content scan")):
        for line in output.splitlines()[-20:]:
            print(f"       {line}")
    return ok


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", help="Base ref to diff against (default: origin/main or main)")
    parser.add_argument("--title", help="Proposed PR title to validate with scripts/check-pr-title.py")
    parser.add_argument("--tests", action="store_true", help="Also run Python framework (and POSIX bench) pytest suites")
    parser.add_argument("--gitleaks", action="store_true", help="Also run gitleaks on <base>..HEAD if installed")
    args = parser.parse_args(argv)

    base = resolve_base(args.base)
    branch = git("branch", "--show-current", check=False).stdout.strip()
    has_upstream = git("cat-file", "-e", f"{UPSTREAM_SNAPSHOT}^{{commit}}", check=False).returncode == 0

    all_ok = True
    all_ok &= run_step("Diff whitespace (working tree)", ["git", "diff", "--check"])
    all_ok &= run_step("Diff whitespace (staged)", ["git", "diff", "--cached", "--check"])
    all_ok &= run_step(f"Diff whitespace ({base}...HEAD)", ["git", "diff", "--check", f"{base}...HEAD"])

    if args.title is not None:
        all_ok &= run_step("PR title", [sys.executable, "scripts/check-pr-title.py", "--", args.title])

    all_ok &= run_step("Repository layout", [sys.executable, "scripts/inferssd/check-layout.py"])
    all_ok &= run_step("Module layering", [sys.executable, "scripts/inferssd/check-layering.py"])

    scan_cmd = [sys.executable, "scripts/public-scan.py"]
    if has_upstream:
        scan_cmd += ["--skip", UPSTREAM_SNAPSHOT]
    if branch:
        scan_cmd += ["--ref", branch]
    scan_cmd.append(f"{base}..HEAD")
    all_ok &= run_step("Public content scan", scan_cmd)

    if args.gitleaks:
        if shutil.which("gitleaks"):
            all_ok &= run_step("Secret scan (gitleaks)", ["gitleaks", "git", f"--log-opts={base}..HEAD"])
        else:
            print("[WARN] Secret scan (gitleaks): gitleaks not found in PATH (skipped)")

    if args.tests:
        test_paths = ["framework/tests"] if os.name == "nt" else ["bench/tests", "framework/tests"]
        all_ok &= run_step("Python tests", [sys.executable, "-m", "pytest", "-q", *test_paths])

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
