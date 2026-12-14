#!/usr/bin/env python3
"""Unit tests for scripts/dev/check-native.py."""

import argparse
import contextlib
import importlib.util
import io
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

spec = importlib.util.spec_from_file_location("check_native", Path(__file__).resolve().parents[1] / "dev" / "check-native.py")
check_native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_native)


class CheckNativeTests(unittest.TestCase):
    def test_default_preset_by_os(self):
        self.assertEqual(check_native.default_preset("Linux"), "linux-cpu")
        self.assertEqual(check_native.default_preset("Darwin"), "macos-metal")
        self.assertEqual(check_native.default_preset("Windows"), "windows-llvm")

    def test_vulkan_presets_are_defined(self):
        presets = check_native.load_presets()
        self.assertIn("linux-vulkan", presets)
        self.assertIn("windows-vulkan", presets)

    def test_build_plan_includes_cgroup_and_extra_args(self):
        args = argparse.Namespace(
            preset="linux-cpu",
            build_dir=None,
            target=None,
            parallel=8,
            cmake_arg=["-DGGML_NATIVE=OFF"],
            ctest_regex="ssd_cpu",
            no_cgroup=False,
            allow_skips=False,
            build_only=False,
            test_only=False,
            dry_run=True,
        )
        preset, build_dir, cmds = check_native.build_plan(
            args,
            system_name="Linux",
            use_systemd_prefix=["systemd-run", "--user", "--scope", "-p", "MemoryMax=8G", "-p", "MemorySwapMax=0"],
        )
        self.assertEqual(preset, "linux-cpu")
        self.assertTrue(str(build_dir).endswith("build-linux-cpu"))
        labels = [c[0] for c in cmds]
        self.assertEqual(labels, ["Configure", "Build", "List CI tests", "Run CI tests"])
        self.assertIn("-DGGML_NATIVE=OFF", cmds[0][1])
        self.assertIn("inferssd-ci-tests", cmds[1][1])
        self.assertEqual(cmds[3][1][0], "systemd-run")
        self.assertIn("ssd_cpu", cmds[3][1])

    def test_cli_documented_cmake_arg_syntax_runs_dry_run(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = check_native.main(["--preset", "linux-cpu", "--cmake-arg=-DGGML_NATIVE=OFF", "--dry-run"])
        self.assertEqual(rc, 0)
        self.assertIn("-DGGML_NATIVE=OFF", out.getvalue())

    def test_unknown_preset_exits(self):
        args = argparse.Namespace(
            preset="nonexistent-preset",
            build_dir=None,
            target=None,
            parallel=None,
            cmake_arg=None,
            ctest_regex=None,
            no_cgroup=True,
            allow_skips=False,
            build_only=True,
            test_only=False,
            dry_run=True,
        )
        with self.assertRaises(SystemExit):
            check_native.build_plan(args)

    def test_inspect_junit_detects_skips_and_passes(self):
        with tempfile.TemporaryDirectory() as td:
            xml_path = Path(td) / "junit.xml"
            xml_path.write_text(
                '<?xml version="1.0" encoding="UTF-8"?>\n'
                '<testsuite name="ci" tests="2" failures="0" skipped="1">\n'
                '  <testcase name="ok_case" status="run"/>\n'
                '  <testcase name="skip_case" status="notrun"><skipped message="SKIP_RETURN_CODE=77"/></testcase>\n'
                "</testsuite>\n",
                encoding="utf-8",
            )
            total, failed, skipped = check_native.inspect_junit(xml_path)
            self.assertEqual(total, 2)
            self.assertEqual(failed, 0)
            self.assertEqual(skipped, ["skip_case"])

    @unittest.skipUnless(shutil.which("ctest"), "ctest not installed")
    def test_ctest_fails_on_skipped_or_empty_selection_and_passes_on_real_pass(self):
        py = sys.executable.replace("\\", "/")
        with tempfile.TemporaryDirectory() as td:
            build_dir = Path(td)
            # 1. Single test returning SKIP_RETURN_CODE 77 must fail by default.
            (build_dir / "CTestTestfile.cmake").write_text(
                f'add_test(skip_only "{py}" "-c" "import sys; sys.exit(77)")\n'
                'set_tests_properties(skip_only PROPERTIES LABELS "ci" SKIP_RETURN_CODE 77)\n',
                encoding="utf-8",
            )
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = check_native.main(["--preset", "linux-cpu", "--build-dir", td, "--test-only", "--no-cgroup"])
            self.assertNotEqual(rc, 0)
            self.assertIn("skip_only", err.getvalue())

            # Explicit --allow-skips permits skipped cases.
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = check_native.main(
                    ["--preset", "linux-cpu", "--build-dir", td, "--test-only", "--no-cgroup", "--allow-skips"]
                )
            self.assertEqual(rc, 0)

            # 2. Empty -L ci selection must fail.
            (build_dir / "CTestTestfile.cmake").write_text(
                f'add_test(other_label "{py}" "-c" "import sys; sys.exit(0)")\n'
                'set_tests_properties(other_label PROPERTIES LABELS "slow")\n',
                encoding="utf-8",
            )
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = check_native.main(["--preset", "linux-cpu", "--build-dir", td, "--test-only", "--no-cgroup"])
            self.assertNotEqual(rc, 0)

            # 3. Real passing test exits 0.
            (build_dir / "CTestTestfile.cmake").write_text(
                f'add_test(real_pass "{py}" "-c" "import sys; sys.exit(0)")\n'
                'set_tests_properties(real_pass PROPERTIES LABELS "ci")\n',
                encoding="utf-8",
            )
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = check_native.main(["--preset", "linux-cpu", "--build-dir", td, "--test-only", "--no-cgroup"])
            self.assertEqual(rc, 0)
            self.assertIn("[PASS]", out.getvalue())


if __name__ == "__main__":
    unittest.main()
