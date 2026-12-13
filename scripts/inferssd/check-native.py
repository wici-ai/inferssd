#!/usr/bin/env python3
"""Configure, build, and run InferSSD's native CI test suite locally for a CMake preset."""

import argparse
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
PRESETS_FILE = ROOT / "CMakePresets.json"


def default_preset(system_name=None):
    sys_name = (system_name or platform.system()).lower()
    if sys_name == "darwin":
        return "macos-metal"
    if sys_name == "windows":
        return "windows-llvm"
    return "linux-cpu"


def load_presets(path=PRESETS_FILE):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {p["name"]: p for p in data.get("configurePresets", []) if not p.get("hidden")}


def resolve_build_dir(preset_name, explicit=None):
    if explicit:
        return Path(explicit)
    return ROOT / f"build-{preset_name}"


def systemd_scope_prefix(use_cgroup, system_name=None):
    sys_name = (system_name or platform.system()).lower()
    if not use_cgroup or sys_name != "linux":
        return []
    sr = shutil.which("systemd-run")
    if not sr:
        return []
    probe = subprocess.run(
        [sr, "--user", "--scope", "-p", "MemoryMax=8G", "-p", "MemorySwapMax=0", "true"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if probe.returncode != 0:
        return []
    return [sr, "--user", "--scope", "-p", "MemoryMax=8G", "-p", "MemorySwapMax=0"]


def inspect_junit(junit_path):
    """Parse CTest JUnit XML and return (total_tests, failed_tests, skipped_names)."""
    root = ET.parse(junit_path).getroot()
    cases = list(root.iter("testcase"))
    skipped = []
    failed = 0
    for tc in cases:
        name = tc.attrib.get("name") or tc.attrib.get("classname") or "<unnamed>"
        status = (tc.attrib.get("status") or "").lower()
        if status == "notrun" or tc.find("skipped") is not None:
            skipped.append(name)
        elif status == "fail" or tc.find("failure") is not None or tc.find("error") is not None:
            failed += 1
    return len(cases), failed, skipped


def build_plan(args, *, system_name=None, use_systemd_prefix=None, junit_path=None):
    preset = args.preset or default_preset(system_name)
    presets = load_presets()
    if preset not in presets:
        available = ", ".join(sorted(presets))
        raise SystemExit(f"Unknown CMake preset '{preset}'. Available non-hidden presets: {available}")
    build_dir = resolve_build_dir(preset, args.build_dir)
    targets = args.target or ["inferssd-ci-tests"]

    cmds = []
    if not args.test_only:
        cfg = ["cmake", "--preset", preset, "-B", str(build_dir)]
        if args.cmake_arg:
            cfg.extend(args.cmake_arg)
        cmds.append(("Configure", cfg))

        bld = ["cmake", "--build", str(build_dir), "--target", *targets]
        if args.parallel:
            bld += ["--parallel", str(args.parallel)]
        cmds.append(("Build", bld))

    if not args.build_only:
        list_cmd = ["ctest", "--test-dir", str(build_dir), "-N", "-L", "ci"]
        if args.ctest_regex:
            list_cmd += ["-R", args.ctest_regex]
        cmds.append(("List CI tests", list_cmd))

        prefix = (
            use_systemd_prefix
            if use_systemd_prefix is not None
            else systemd_scope_prefix(not args.no_cgroup, system_name=system_name)
        )
        run_cmd = [*prefix, "ctest", "--test-dir", str(build_dir), "--output-on-failure", "--no-tests=error", "-L", "ci"]
        if junit_path is not None:
            run_cmd += ["--output-junit", str(junit_path)]
        if args.ctest_regex:
            run_cmd += ["-R", args.ctest_regex]
        if args.parallel:
            run_cmd += ["-j", str(args.parallel)]
        cmds.append(("Run CI tests", run_cmd))

    return preset, build_dir, cmds


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", help="CMake configure preset (default: linux-cpu / macos-metal / windows-llvm)")
    parser.add_argument("--build-dir", help="Override build directory (default: build-<preset>)")
    parser.add_argument("--target", action="append", help="Build target(s) (default: inferssd-ci-tests)")
    parser.add_argument("--parallel", "-j", type=int, help="Parallel build and ctest job count")
    parser.add_argument(
        "--cmake-arg",
        action="append",
        help="Extra CMake configure argument (repeatable; use --cmake-arg=-DGGML_NATIVE=OFF)",
    )
    parser.add_argument("--ctest-regex", "-R", help="Optional CTest -R regex filter while iterating")
    parser.add_argument("--no-cgroup", action="store_true", help="Do not wrap Linux ctest in an 8 GiB systemd user scope")
    parser.add_argument("--allow-skips", action="store_true", help="Allow skipped CTest cases instead of failing")
    parser.add_argument("--build-only", action="store_true", help="Configure and build without running ctest")
    parser.add_argument("--test-only", action="store_true", help="Run ctest on an existing build directory without rebuilding")
    parser.add_argument("--dry-run", action="store_true", help="Print the commands without executing them")
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory(prefix="inferssd-ctest-") as td:
        junit_path = None if (args.dry_run or args.build_only) else Path(td) / "ctest-junit.xml"
        preset, build_dir, cmds = build_plan(args, junit_path=junit_path)
        print(f"[INFO] preset={preset} build_dir={build_dir}")
        for label, cmd in cmds:
            print(f"[STEP] {label}: {' '.join(cmd)}")
            if args.dry_run:
                continue
            res = subprocess.run(cmd, cwd=str(ROOT))
            if res.returncode != 0:
                print(f"[FAIL] {label} exited with code {res.returncode}", file=sys.stderr)
                return res.returncode
        if junit_path is not None:
            if not junit_path.is_file():
                print("[FAIL] CTest did not produce a JUnit report to verify test execution.", file=sys.stderr)
                return 1
            total, failed, skipped = inspect_junit(junit_path)
            if total == 0:
                print("[FAIL] No CI tests executed.", file=sys.stderr)
                return 1
            if failed > 0:
                print(f"[FAIL] {failed} CI test(s) failed.", file=sys.stderr)
                return 1
            if skipped and not args.allow_skips:
                print(
                    f"[FAIL] Unexpected skipped CI test(s) ({len(skipped)}/{total}): {', '.join(skipped)}",
                    file=sys.stderr,
                )
                return 1
    print("[PASS] Native verification completed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
