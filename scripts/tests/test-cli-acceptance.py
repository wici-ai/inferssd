#!/usr/bin/env python3
"""Portable tests for the CLI acceptance scripts. No real packages are executed."""

from __future__ import annotations

import argparse
import gzip
import importlib.util
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

CLI_ACCEPTANCE = Path(__file__).resolve().parents[1] / "dev" / "cli-acceptance"


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, CLI_ACCEPTANCE / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


m = load_script("macos_package")
live = load_script("live")


def archive(root, build, unsafe=None):
    name = f"inferssd-240101.{build}-macos-arm64"
    path = root / (name + ".tar.gz")
    with tarfile.open(path, "w:gz") as tar:
        for member in (
            "activate",
            "bin/inferssd",
            "bin/inferssd-server",
            "engine-resources.json",
            "python/bin/python3.12",
        ):
            info = tarfile.TarInfo(name + "/" + member)
            info.size = 1
            tar.addfile(info, io.BytesIO(b"x"))
        link = tarfile.TarInfo(name + "/python/bin/python3")
        link.type = tarfile.SYMTYPE
        link.linkname = unsafe or "python3.12"
        tar.addfile(link)
    data = {
        "schema": "inferssd-package 1",
        "platform": "darwin-arm64",
        "minimum_macos": "15.0",
        "name": name,
        "file": path.name,
        "label": "build-" + str(build),
        "version": f"240101.{build}",
        "sha256": m.digest(path),
        "size": path.stat().st_size,
        "url": "https://invalid.invalid/no-network",
    }
    manifest = root / (name + ".json")
    manifest.write_text(json.dumps(data), encoding="utf8")
    return path, manifest, data


class MacPackageTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        (self.root / "scripts").mkdir()
        (self.root / "scripts/install.sh").touch()
        for file in ("contract.py", "listing.json"):
            (self.root / file).touch()
        self.base = archive(self.root, 1)
        self.new = archive(self.root, 2)
        self.model = self.root / "local model \u03a9.gguf"
        self.model.write_bytes(b"GGUFunmodified")
        self.args = argparse.Namespace(
            model=self.model,
            repo=self.root,
            qa=self.root,
            baseline=self.base[0],
            candidate=self.new[0],
            check_only=True,
            audit=False,
            out=self.root / "proof.json",
            timeout=5,
            context=8192,
            expected="OK",
            machine=None,
        )
        self.result = {"checks": [], "status": "failed", "model_sha256": m.digest(self.model)}

    def test_default_locations_are_relative_to_the_script(self):
        args = [
            "macos_package.py",
            "--baseline",
            str(self.base[0]),
            "--candidate",
            str(self.new[0]),
            "--model",
            str(self.model),
            "--out",
            str(self.args.out),
            "--check-only",
        ]
        with patch.object(sys, "argv", args):
            parsed = m.parse_args()
        self.assertEqual(parsed.repo, Path(__file__).resolve().parents[2])
        self.assertEqual(parsed.qa, CLI_ACCEPTANCE)

    def test_input_only_never_executes(self):
        before = m.digest(self.base[1])
        with (
            patch.object(m.sp, "run", side_effect=AssertionError),
            patch.object(m.sp, "Popen", side_effect=AssertionError),
        ):
            m.execute(self.args, self.result)
        self.assertEqual(self.result["status"], "inputs_only")
        self.assertEqual(m.digest(self.base[1]), before)
        self.assertNotIn(str(self.root), json.dumps(self.result))

    def test_platform_guard(self):
        self.args.check_only = False
        with (
            patch.object(m.sys, "platform", "linux"),
            self.assertRaisesRegex(m.Failure, "Apple silicon"),
        ):
            m.execute(self.args, self.result)

    def test_file_only_manifest(self):
        path, manifest, details = m.stage(self.base[0], self.root / "\u03a9 with spaces")
        self.assertEqual(details["url"], path.as_uri())
        self.assertNotIn("invalid.invalid", manifest.read_text())

    def test_tampered_or_incompatible(self):
        for change in (
            {"size": 0},
            {"sha256": "0" * 64},
            {"name": "../bad"},
            {"version": "9.0"},
            {"platform": "windows-x64"},
            {"schema": "other"},
        ):
            with self.subTest(change=change), self.assertRaises(m.Failure):
                m.validate_archive(self.base[0], {**self.base[2], **change})

    def test_external_links_rejected(self):
        for n, bad in enumerate(("/outside", "../../../other/file"), 10):
            package, _, listing = archive(self.root, n, bad)
            with self.assertRaisesRegex(m.Failure, "link"):
                m.validate_archive(package, listing)

    def test_same_package_rejected(self):
        self.args.candidate = self.args.baseline
        with self.assertRaisesRegex(m.Failure, "identical"):
            m.execute(self.args, self.result)

    def test_failure_does_not_leak_or_overwrite(self):
        self.model.write_bytes(b"not a model")
        with (
            patch.object(m, "parse_args", return_value=self.args),
            patch("sys.stdout", io.StringIO()),
            patch("sys.stderr", io.StringIO()),
        ):
            self.assertEqual(m.main(), 1)
            first = self.args.out.read_bytes()
            self.assertEqual(m.main(), 2)
            self.assertEqual(self.args.out.read_bytes(), first)
            self.assertEqual(json.loads(first)["status"], "failed")
            self.assertNotIn(str(self.root), first.decode())

    def test_environment_is_private(self):
        with patch.dict(
            os.environ,
            {
                "INFERSSD_REF": "bad",
                "OPENAI_API_KEY": "fake",
                "INFERSSD_RESOURCES": "bad",
                "INFERSSD_FROM_SOURCE": "1",
                "PYTHONPATH": "bad",
                "HTTPS_PROXY": "bad",
            },
        ):
            env = m.isolated(self.root)
        self.assertNotIn("bad", env.values())
        self.assertNotIn("OPENAI_API_KEY", env)
        self.assertNotIn("INFERSSD_FROM_SOURCE", env)
        self.assertEqual(env["CFFIXED_USER_HOME"], str(self.root / "home"))

    def test_reject_stale_or_broken_cleanup(self):
        self.assertIsNone(m.new_run(self.root, set(self.root.iterdir())))
        before = set(self.root.iterdir())
        (self.root / "untrusted").mkdir()
        with self.assertRaises(m.Failure):
            m.new_run(self.root, before)
        (self.root / "guardian-cleanup.json").write_text('{"worker_group_gone":false}')
        (self.root / "ownership.json").write_text("{}")
        with self.assertRaises(m.Failure):
            m.verify_cleanup(self.root, 12345)

    def test_resource_scope_must_be_gone(self):
        (self.root / "guardian-cleanup.json").write_text(
            '{"worker_group_gone":true,"cleanup_receipt_confirmed":true}'
        )
        (self.root / "ownership.json").write_text(
            '{"status":"passed","server":{"owned_processes_gone":true,"resource_scope_gone":false}}'
        )
        with self.assertRaises(m.Failure):
            m.verify_cleanup(self.root, 12345)

    def test_wrong_or_empty_model_reply(self):
        m.checked_answer("OK\n", "OK")
        for raw, expected in [("no", "OK"), ("", None)]:
            with self.assertRaises(m.Failure):
                m.checked_answer(raw, expected)

    def test_menu_transcript(self):
        suite = m.Suite(self.args, self.root, self.result)
        suite.port = 12345
        fake = Mock()
        fake.poll.return_value = 0
        fake.wait.return_value = 0
        message = [
            b"  1  [running] x  127.0.0.1:12345\nSelect a model",
            b"x at 127.0.0.1:12345 (attached, ready)\nEnter a message or /help for commands.",
        ]

        def decision():
            return None if message else 0

        fake.poll.side_effect = decision
        with (
            patch.dict(sys.modules, {"pty": Mock(openpty=lambda: (71, 72))}),
            patch.object(m.sp, "Popen", return_value=fake),
            patch("select.select", return_value=([71], [], [])),
            patch("os.read", side_effect=lambda *_: message.pop(0)),
            patch("os.write") as write,
            patch("os.close"),
        ):
            suite.menu("test")
        self.assertEqual([x.args[1] for x in write.call_args_list], [b"\n", b"/exit\n"])

    def test_simulated_three_stages_both_entry_points(self):
        base = m.stage(self.base[0], self.root / "old")
        new = m.stage(self.new[0], self.root / "new")
        suite = m.Suite(self.args, self.root, self.result)
        current = suite.data / "current"
        pointer = [None]
        original_resolve = Path.resolve
        original_link = Path.is_symlink

        def resolve(p, *a, **kw):
            return pointer[0] if p == current else original_resolve(p, *a, **kw)

        def is_link(p):
            return True if p == current else original_link(p)

        def activate(package):
            pointer[0] = package
            suite.user.parent.mkdir(parents=True, exist_ok=True)
            suite.user.write_text(str(package / "bin/inferssd"), encoding="utf8")

        def command(action, argv, code=0, extra=None):
            latest = suite.phase == "candidate"
            target = new if latest else base
            if action == "install.sh":
                self.assertEqual(extra, {"INFERSSD_PACKAGES": target[1].as_uri()})
                package = suite.data / "releases" / ("package." + suite.phase) / target[2]["name"]
                package.mkdir(parents=True)
                activate(package)
                return "", ""
            if action == "original activate":
                activate(argv[0].parent)
                return "", ""
            if action == "version":
                return json.dumps({"label": target[2]["label"]}), ""
            if action == "help":
                names = "cli,serve,model-options,profile,diffusion"
                return "usage: {" + names + (
                    ",models,doctor,start,chat" if latest else ""
                ) + "}", ""
            if action == "contract":
                self.assertEqual(argv[5], self.args.qa / "contract.py")
                self.assertEqual(argv[-2:], ["--stage", "v1" if latest else "baseline"])
                return ("v1: 23/23 passed" if latest else "baseline: 10/10 passed"), ""
            if action.endswith("usage") or action == "chat absent":
                self.assertEqual(code, 2)
                return "", "usage: error"
            if action == "models":
                return json.dumps(
                    {"models": [{"model": [suite.model.name], "bytes": self.model.stat().st_size}]}
                ), ""
            if action == "doctor":
                return (
                    '{"checks":[{"id":"engine","status":"pass"},{"id":"models","status":"pass"}]}',
                    "",
                )
            if action == "chat --attach":
                return "OK\n", ""
            raise AssertionError(action)

        launches = []

        def launch(cmd, **kwargs):
            mode = cmd[1]
            launches.append(mode)
            run = suite.runs / f"{len(launches):032x}"
            run.mkdir(parents=True)
            (run / "server-state.json").write_text('{"pid":456,"returncode":null}')
            if mode == "serve" and suite.phase == "candidate":
                (suite.state / f"serve-{suite.port}.json").write_text(
                    json.dumps({"run_id": run.name})
                )
            (run / "guardian-cleanup.json").write_text(
                '{"worker_group_gone":true,"cleanup_receipt_confirmed":true}'
            )
            (run / "ownership.json").write_text(
                '{"status":"passed","server":{"owned_processes_gone":true,"resource_scope_gone":true}}'
            )
            process = Mock()
            process.communicate.return_value = (b"OK\n", None)
            process.poll.return_value = None if mode == "serve" else 0
            process.returncode = 0

            def wait(**kwargs):
                self.assertTrue((run / "STOP").is_file())
                return 0

            process.wait.side_effect = wait
            return process

        def probe(cmd, **kw):
            self.assertEqual(cmd[0], "/usr/sbin/lsof")
            return subprocess.CompletedProcess(
                cmd, 0, stdout=f"p456\0n127.0.0.1:{suite.port}\0".encode()
            )

        conn = Mock()
        conn.getresponse.return_value.status = 200
        conn.getresponse.return_value.read.return_value = b'{"status":"ok"}'
        with (
            patch.object(m, "port_number", return_value=12345),
            patch.object(m.socket, "socket") as sock,
            patch.object(Path, "resolve", resolve),
            patch.object(Path, "is_symlink", is_link),
            patch.object(suite, "run", side_effect=command),
            patch.object(suite, "menu") as menu,
            patch.object(m.sp, "Popen", side_effect=launch),
            patch.object(m.sp, "run", side_effect=probe),
            patch.object(m.http.client, "HTTPConnection", return_value=conn),
        ):
            sock.return_value.__enter__.return_value.connect_ex.return_value = 1
            suite.exercise(base, new)
        self.assertEqual(launches, ["cli", "serve"] * 6)
        self.assertEqual(menu.call_count, 2)
        self.assertEqual(
            [x["passed"] for x in self.result["checks"] if x["check"] == "contract"],
            [10, 10, 23, 23, 10, 10],
        )
        self.assertTrue(self.result["checks"][-1]["retained_stale_index"])
        self.assertEqual(m.digest(self.model), self.result["model_sha256"])
        self.assertFalse(suite.active)


class LiveChecks(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_runtime_device_buffers(self):
        for backend, device in [
            ("Metal", "MTL0"),
            ("Metal", "MTL0_Mapped"),
            ("Metal", "MTL1_Private"),
            ("CUDA", "CUDA1_Split"),
            ("ROCm", "ROCm0"),
            ("Vulkan", "Vulkan0"),
        ]:
            with self.subTest(device=device):
                with gzip.open(self.root / "server.log.gz", "wt", encoding="utf-8") as log:
                    log.write("load_tensors: offloaded 3/7 layers to GPU\n")
                    log.write(f"load_tensors: {device:>12} model buffer size =     4.25 MiB\n")
                report = live.gpu_evidence(self.root, backend)
                self.assertEqual(report["offloaded_layers"], 3)
                self.assertEqual(report["model_buffers_mib"], {device: 4.25})

    def test_reject_cpu_wrong_device_or_no_offload(self):
        for layers, device, size in [
            ("0/7", "CUDA0", "8.25"),
            ("8/7", "CUDA0", "8.25"),
            ("7/7", "CUDA0", "0.00"),
            ("7/7", "CPU_Mapped", "8.25"),
            ("7/7", "CUDA_Host", "8.25"),
            ("7/7", "ROCm0", "8.25"),
        ]:
            with self.subTest(device=device, layers=layers, size=size):
                (self.root / "server.log").write_text(
                    f"load_tensors: offloaded {layers} layers to GPU\n"
                    f"load_tensors: {device} model buffer size = {size} MiB\n",
                    encoding="utf-8",
                )
                with self.assertRaises(live.Failure):
                    live.gpu_evidence(self.root, "CUDA")

    def test_previous_placement_does_not_count(self):
        (self.root / "server.log").write_text(
            "load_tensors: offloaded 7/7 layers to GPU\n"
            "load_tensors: CUDA0 model buffer size = 8.25 MiB\n"
            "load_tensors: loading model tensors, this can take a while...\n"
            "load_tensors: CPU_Mapped model buffer size = 8.25 MiB\n",
            encoding="utf-8",
        )
        with self.assertRaises(live.Failure):
            live.gpu_evidence(self.root, "CUDA")

    def test_isolation_preserves_the_session(self):
        with patch.dict(
            os.environ,
            {"INFERSSD_HOME": "old", "HF_TOKEN": "dummy", "XDG_RUNTIME_DIR": "session"},
            clear=True,
        ):
            env = live.isolated(self.root, self.root / "engine-resources.json")
        self.assertEqual(env["XDG_RUNTIME_DIR"], "session")
        self.assertNotIn("HF_TOKEN", env)
        self.assertEqual(env["INFERSSD_HOME"], str(self.root / "data"))
        for key in ("HOME", "USERPROFILE", "XDG_STATE_HOME", "LOCALAPPDATA"):
            self.assertEqual(Path(env[key]).parent, self.root)


if __name__ == "__main__":
    unittest.main()
