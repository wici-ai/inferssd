#!/usr/bin/env python3
"""Verify a local Apple silicon package upgrade and rollback with a single-file GGUF.

Use trusted .tar.gz packages and their matching .json manifests. Run as a non-root
test account on an idle Mac. Use --check-only on any host to validate inputs
without running the installer or packaged code.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import platform
import posixpath
import re
import shutil
import socket
import subprocess as sp
import sys
import tarfile
import tempfile
import time
from pathlib import Path, PurePosixPath


class Failure(Exception):
    """Only static, non-sensitive messages belong in evidence."""


def check(condition, reason):
    if not condition:
        raise Failure(reason)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_archive(path, listing):
    name = listing.get("name", "")
    check(
        listing.get("schema") == "inferssd-package 1" and listing.get("platform") == "darwin-arm64",
        "incorrect package schema or platform",
    )
    check(re.fullmatch(r"inferssd-[0-9]{6}\.[0-9]+-macos-arm64", name), "unexpected package name")
    check(name == "inferssd-" + listing["version"] + "-macos-arm64", "name/version mismatch")
    check(listing.get("file") == path.name == name + ".tar.gz", "archive filename mismatch")
    check(
        re.fullmatch(r"\d+(?:\.\d+)*", listing["minimum_macos"]) and listing["label"],
        "invalid release metadata",
    )
    check(
        path.stat().st_size == listing["size"] and digest(path) == listing["sha256"],
        "archive size or SHA-256 mismatch",
    )
    required = {
        "activate",
        "bin/inferssd",
        "bin/inferssd-server",
        "python/bin/python3",
        "engine-resources.json",
    }
    with tarfile.open(path, "r:gz") as archive:
        for member in archive:
            parts = PurePosixPath(member.name).parts
            check(parts and parts[0] == name and ".." not in parts, "unsafe archive path")
            check(
                member.isfile() or member.isdir() or member.issym() or member.islnk(),
                "unsupported tar entry",
            )
            if member.issym() or member.islnk():
                base = posixpath.dirname(member.name) if member.issym() else ""
                target = posixpath.normpath(posixpath.join(base, member.linkname))
                check(target.startswith(name + "/"), "archive link leaves package")
            if not member.isdir():
                required.discard("/".join(parts[1:]))
    check(not required, "archive lacks a required entry")


def stage(source, directory):
    directory.mkdir()
    local = directory / source.name
    shutil.copyfile(source, local)
    listing = read(source.with_name(source.name.removesuffix(".tar.gz") + ".json"))
    validate_archive(local, listing)
    # Ignore any publication URL from the sidecar. Do not alter input archives or metadata.
    listing["url"] = local.resolve().as_uri()
    manifest = local.with_name(listing["name"] + ".json")
    manifest.write_text(json.dumps(listing), encoding="utf-8")
    return local, manifest, listing


def isolated(root):
    home = root / "home"
    temp = root / "tmp"
    for d in (home, temp):
        d.mkdir()
    return {
        "HOME": str(home),
        "CFFIXED_USER_HOME": str(home),
        "USERPROFILE": str(home),
        "TMPDIR": str(temp),
        "TMP": str(temp),
        "TEMP": str(temp),
        "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
        "LANG": "en_US.UTF-8",
        "LC_ALL": "en_US.UTF-8",
        "CURL_HOME": str(home),
        "HF_HOME": str(home / "hf"),
        "HF_HUB_OFFLINE": "1",
        "PYTHONUTF8": "1",
        "NO_COLOR": "1",
    }


def one_json(value):
    check(len(value.splitlines()) == 1, "expected one JSON line")
    return json.loads(value)


def port_number():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def checked_answer(raw, expected):
    text = raw.strip()
    check(text and (expected is None or text == expected), "empty or unexpected model reply")


def new_run(runs, before):
    created = set(runs.iterdir()) - before if runs.exists() else set()
    if not created:
        return None
    check(len(created) == 1, "unexpected extra engine run")
    path = created.pop()
    check(
        re.fullmatch("[0-9a-f]{32}", path.name)
        and path.is_dir()
        and not path.is_symlink()
        and path.resolve().parent == runs.resolve(),
        "unsafe engine run directory",
    )
    return path


def verify_cleanup(run, port):
    cleanup = read(run / "guardian-cleanup.json")
    receipt = read(run / "ownership.json")
    check(
        cleanup["worker_group_gone"]
        and cleanup["cleanup_receipt_confirmed"]
        and receipt["status"] == "passed"
        and receipt["server"]["owned_processes_gone"]
        and receipt["server"]["resource_scope_gone"],
        "cleanup was not confirmed",
    )
    with socket.socket() as s:
        s.settimeout(1)
        check(s.connect_ex(("127.0.0.1", port)) != 0, "test port still busy")


class Suite:
    def __init__(self, args, root, result):
        self.args = args
        self.root = root
        self.result = result
        self.env = isolated(root)
        self.data = root / "home/.local/share/inferssd"
        self.user = root / "home/.local/bin/inferssd"
        self.model = self.data / "models/acceptance.gguf"
        self.state = self.data / "state"
        self.runs = self.state / "runs"
        self.port = None
        self.old_help = {}
        self.phase = "input"
        self.entry = "setup"
        self.action = "inputs"
        self.active = False

    def note(self, name, **details):
        self.result["checks"].append(
            dict(phase=self.phase, entry=self.entry, check=name, **details)
        )

    def run(self, action, argv, code=0, extra=None):
        self.action = action
        p = sp.run(
            argv,
            check=False,
            cwd=self.root,
            env={**self.env, **(extra or {})},
            stdin=sp.DEVNULL,
            capture_output=True,
            timeout=self.args.timeout,
        )
        check(p.returncode == code, f"{action} returned {p.returncode}, expected {code}")
        return p.stdout.decode("utf-8"), p.stderr.decode("utf-8", "replace")

    def install(self, bundle):
        _, manifest, meta = bundle
        self.entry = "installer"
        self.run(
            "install.sh",
            ["/bin/sh", self.args.repo / "scripts/install.sh"],
            extra={"INFERSSD_PACKAGES": manifest.as_uri()},
        )
        current = self.data / "current"
        check(current.is_symlink(), "current is not a symlink")
        package = current.resolve(strict=True)
        check(
            package.parent.parent == self.data / "releases" and package.name == meta["name"],
            "installation target mismatch",
        )
        self.note("install.sh", local=True)
        return package

    def load_args(self):
        opts = ["--context", str(self.args.context), "--port", str(self.port), "-m", self.model]
        if self.args.machine:
            opts += ["--machine", self.root / "machine.json"]
        return opts

    def ready(self, owner, before):
        deadline = time.monotonic() + self.args.timeout
        while time.monotonic() < deadline:
            check(owner.poll() is None, "serve exited before readiness")
            run = new_run(self.runs, before)
            if run and (run / "server-state.json").is_file():
                status = read(run / "server-state.json")
                pid = status["pid"]
                check(
                    type(pid) is int and pid > 0 and status["returncode"] is None,
                    "invalid server state",
                )
                probe = sp.run(
                    [
                        "/usr/sbin/lsof",
                        "-nP",
                        "-a",
                        "-p",
                        str(pid),
                        "-iTCP:" + str(self.port),
                        "-sTCP:LISTEN",
                        "-F0pn",
                    ],
                    check=False,
                    env=self.env,
                    cwd=self.root,
                    capture_output=True,
                    timeout=10,
                )
                if probe.returncode == 0 and (f"n127.0.0.1:{self.port}\0").encode() in probe.stdout:
                    try:
                        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=4)
                        conn.request("GET", "/health")
                        response = conn.getresponse()
                        raw = response.read()
                        if (
                            response.status == 200
                            and json.loads(raw).get("status") == "ok"
                            and (self.phase != "candidate" or self.index_matches(run))
                        ):
                            return run, pid
                    except (OSError, http.client.HTTPException):
                        pass
                    finally:
                        conn.close()
            time.sleep(0.25)
        raise Failure("listener or health check timed out")

    def index_matches(self, run):
        index = self.state / f"serve-{self.port}.json"
        return index.exists() and read(index).get("run_id") == run.name

    def menu(self, exe):
        import pty
        import select

        self.action = "interactive selection"
        master, slave = pty.openpty()
        child = None
        try:
            child = sp.Popen(
                [exe, "chat"], cwd=self.root, env=self.env, stdin=slave, stdout=slave, stderr=slave
            )
            deadline = time.monotonic() + self.args.timeout
            for token, reply in ((b"Select a model", b"\n"), (b"commands.", b"/exit\n")):
                data = b""
                while token not in data:
                    check(
                        child.poll() is None and time.monotonic() < deadline,
                        "terminal prompt unavailable",
                    )
                    if select.select([master], [], [], 0.25)[0]:
                        chunk = os.read(master, 4096)
                        check(chunk and len(data) < 65536, "unexpected terminal output")
                        data += chunk
                check(
                    f"127.0.0.1:{self.port}".encode() in data, "terminal selected another service"
                )
                if token == b"commands.":
                    check(b"attached" in data, "terminal did not reuse the owner")
                os.write(master, reply)
            check(child.wait(timeout=30) == 0, "terminal session failed")
            self.note("chat menu", selected_by_enter=True)
        finally:
            os.close(slave)
            os.close(master)
            if child is not None and child.poll() is None:
                child.terminate()
                child.wait(timeout=30)

    def owned(self, exe, mode):
        self.action = mode
        before = set(self.runs.iterdir()) if self.runs.is_dir() else set()
        argv = [exe, mode, *self.load_args()]
        if mode == "cli":
            argv += ["-p", "hello", "-n", "16"]
        check(mode in ("cli", "serve"), "invalid owner")
        with tempfile.TemporaryFile(dir=self.root) as log:
            owner = sp.Popen(
                argv,
                env=self.env,
                cwd=self.root,
                stdin=sp.DEVNULL,
                stdout=sp.PIPE if mode == "cli" else log,
                stderr=log,
            )
            self.active = True
            try:
                if mode == "cli":
                    stdout = owner.communicate(timeout=self.args.timeout)[0]
                    checked_answer(stdout.decode("utf8"), self.args.expected)
                else:
                    run, pid = self.ready(owner, before)
                    if self.phase == "candidate":
                        self.menu(exe)
                        answer, _ = self.run(
                            "chat --attach",
                            [
                                exe,
                                "chat",
                                "--attach",
                                "--port",
                                str(self.port),
                                "-p",
                                "hello",
                                "-n",
                                "16",
                            ],
                        )
                        checked_answer(answer, self.args.expected)
                        status = read(run / "server-state.json")
                        check(
                            self.index_matches(run)
                            and status["pid"] == pid
                            and status["returncode"] is None
                            and owner.poll() is None
                            and not (run / "STOP").exists()
                            and new_run(self.runs, before) == run,
                            "attachment affected owner",
                        )
                        self.note("chat --attach", same_pid_and_run=True)
            finally:
                run = new_run(self.runs, before)
                if owner.poll() is None:
                    if run is not None:
                        (run / "STOP").touch()
                    try:
                        owner.wait(timeout=75 if run else 3)
                    except sp.TimeoutExpired:
                        owner.terminate()
                        owner.wait(timeout=45)
            self.action = mode + " cleanup"
            check(owner.returncode == 0 and run is not None, "owned command failed")
            verify_cleanup(run, self.port)
            self.active = False
            self.note(mode, exit=0, cleanup=True)

    def inspect_entry(self, package, meta, which):
        self.entry = which
        exe = self.user if which == "installed" else package / "bin/inferssd"
        version, _ = self.run("version", [exe, "--version", "--json"])
        check(one_json(version)["label"] == meta["label"], "wrong build label")
        help_text, _ = self.run("help", [exe, "--help"])
        match = re.search(r"\{([^{}\n]+)\}", help_text)
        check(match is not None, "no command list")
        commands = match[1].split(",")
        old = {"cli", "serve", "model-options", "profile", "diffusion"}
        extras = {"chat", "models", "doctor", "start"}
        candidate = self.phase == "candidate"
        check(
            len(commands) == len(set(commands))
            and set(commands) == (old | extras if candidate else old),
            "wrong command list",
        )
        if self.phase == "baseline":
            self.old_help[which] = help_text
        if self.phase == "rollback":
            check(help_text == self.old_help[which], "help changed after rollback")
        self.note("version and help", commands=sorted(commands))
        resources = package / "engine-resources.json"
        stage = "v1" if candidate else "baseline"
        count = 23 if candidate else 10
        result, _ = self.run(
            "contract",
            [
                package / "python/bin/python3",
                "-I",
                "-B",
                "-X",
                "utf8",
                self.args.qa / "contract.py",
                "--cli",
                exe,
                "--resources",
                resources,
                "--stage",
                stage,
            ],
        )
        check(
            f"{stage}: {count}/{count} passed" in result.splitlines(), "contract summary mismatch"
        )
        self.note("contract", passed=count)
        for cmd in ("cli", "serve"):
            out, err = self.run(cmd + " usage", [exe, cmd], code=2)
            check(not out.strip() and "usage:" in err.lower(), "legacy usage stream mismatch")
            self.note(cmd + " missing model", exit=2)
        if candidate:
            out, _ = self.run("models", [exe, "models", "--json"])
            models = one_json(out)["models"]
            check(
                len(models) == 1
                and models[0]["model"] == [self.model.name]
                and models[0]["bytes"] == self.model.stat().st_size,
                "model listing mismatch",
            )
            out, _ = self.run("doctor", [exe, "doctor", "--json"])
            checks = one_json(out)["checks"]
            statuses = {c["id"]: c["status"] for c in checks}
            check(
                len(checks) == len(statuses)
                and statuses["engine"] == statuses["models"] == "pass"
                and all(s in ("pass", "warn") for s in statuses.values()),
                "invalid diagnostics",
            )
            self.note("models and doctor", models=1, status=statuses)
        else:
            self.run("chat absent", [exe, "chat", "--help"], code=2)
            self.note("chat absent", exit=2)
        self.owned(exe, "cli")
        self.owned(exe, "serve")
        self.model_check()

    def model_check(self):
        check(
            self.model.is_file()
            and not self.model.is_symlink()
            and digest(self.model) == self.result["model_sha256"],
            "test GGUF changed",
        )
        self.note("model unchanged")

    def exercise(self, base, candidate):
        self.port = port_number()
        self.model.parent.mkdir(parents=True)
        shutil.copyfile(self.args.model, self.model)
        self.model_check()
        if self.args.machine:
            shutil.copyfile(self.args.machine, self.root / "machine.json")
        if self.args.audit:
            self.run(
                "package audit",
                [
                    "/bin/bash",
                    self.args.repo / "scripts/release/check-package-macos.sh",
                    "--skip-profile",
                    candidate[0],
                ],
            )
            self.note("candidate package audit", profile_skipped=True)
        for self.phase, bundle in [
            ("baseline", base),
            ("candidate", candidate),
            ("rollback", base),
        ]:
            self.entry = "installer"
            if self.phase == "baseline":
                original = package = self.install(bundle)
            elif self.phase == "candidate":
                upgraded = package = self.install(bundle)
                check(
                    original.is_dir() and original != upgraded, "upgrade did not retain old package"
                )
            else:
                self.run("original activate", [original / "activate"])
                package = original
                check(
                    upgraded.is_dir() and (self.data / "current").resolve(strict=True) == original,
                    "rollback target mismatch",
                )
                self.note("activate", original_restored=True, candidate_retained=True)
            check(
                self.user.is_file()
                and str(package / "bin/inferssd") in self.user.read_text(encoding="utf8"),
                "installed wrapper points elsewhere",
            )
            self.model_check()
            for entry in ("installed", "package"):
                self.inspect_entry(package, bundle[2], entry)
            stale = self.state / f"serve-{self.port}.json"
            if self.phase == "candidate":
                prior = stale.read_bytes() if stale.exists() else None
            if self.phase == "rollback":
                check(
                    (stale.read_bytes() if stale.exists() else None) == prior,
                    "older CLI modified candidate index",
                )
                self.note("rollback index", retained_stale_index=prior is not None)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--qa", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--baseline", type=Path, required=True, help="previous .tar.gz package")
    parser.add_argument("--candidate", type=Path, required=True, help="new .tar.gz package")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--machine", type=Path)
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument(
        "--expected", help="exact answer to hello, excluding surrounding whitespace"
    )
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--out", type=Path, required=True, help="new JSON report file")
    parser.add_argument(
        "--check-only", action="store_true", help="inspect local inputs, never execute packages"
    )
    parser.add_argument(
        "--audit",
        action="store_true",
        help="also run the official candidate package checker, requires otool",
    )
    args = parser.parse_args()
    for field in ("repo", "qa", "baseline", "candidate", "model", "machine"):
        val = getattr(args, field)
        if val is not None:
            setattr(args, field, val.resolve())
    if args.timeout < 1 or args.context < 1 or (args.audit and args.check_only):
        parser.error("invalid timeout/context or incompatible audit and check-only")
    return args


def execute(args, result):
    if not args.check_only:
        check(
            sys.platform == "darwin" and platform.machine() == "arm64",
            "real checks require a native Apple silicon Mac",
        )
        check(os.geteuid() != 0, "use a non-root test account")
    check(
        all(
            p.is_file()
            for p in (
                args.repo / "scripts/install.sh",
                args.qa / "contract.py",
                args.qa / "listing.json",
            )
        ),
        "missing installer or QA files",
    )
    check(
        args.model.is_file()
        and not re.search(r"-\d{5}-of-\d{5}\.gguf$", args.model.name, re.IGNORECASE),
        "provide a single-file main GGUF",
    )
    with args.model.open("rb") as stream:
        check(stream.read(4) == b"GGUF", "wrong model magic")
    if args.machine:
        check(isinstance(read(args.machine), dict), "invalid machine file")
    result["model_sha256"] = digest(args.model)
    result["installer_sha256"] = digest(args.repo / "scripts/install.sh")
    result["contract_sha256"] = digest(args.qa / "contract.py")
    root = Path(
        tempfile.mkdtemp(prefix="inferssd-macos-", dir=None if args.check_only else "/private/tmp")
    ).resolve()
    suite = None
    try:
        base = stage(args.baseline, root / "base")
        candidate = stage(args.candidate, root / "candidate")
        check(
            base[2]["sha256"] != candidate[2]["sha256"],
            "baseline and candidate archives are identical",
        )
        result.update(baseline_sha256=base[2]["sha256"], candidate_sha256=candidate[2]["sha256"])
        if args.check_only:
            result["status"] = "inputs_only"
            return
        result.update(
            macOS=platform.mac_ver()[0],
            architecture=platform.machine(),
            audit=args.audit,
            profile="supplied" if args.machine else "isolated auto",
            exact_answer=args.expected is not None,
        )
        suite = Suite(args, root, result)
        suite.exercise(base, candidate)
        result["status"] = "passed"
    finally:
        if suite and result["status"] != "passed":
            result["location"] = {
                "phase": suite.phase,
                "entry": suite.entry,
                "action": suite.action,
            }
        if suite and suite.active:
            result["cleanup_unconfirmed"] = True
            print("Cleanup unconfirmed. Isolated workspace retained:", root, file=sys.stderr)
        else:
            shutil.rmtree(root)


def main():
    args = parse_args()
    result = {"schema_version": 1, "status": "failed", "checks": []}
    try:
        stream = args.out.open("x", encoding="utf-8")
    except OSError:
        print("Use a new output file under an existing directory.", file=sys.stderr)
        return 2
    with stream:
        try:
            execute(args, result)
        # Keep exception details and subprocess output out of the shareable report.
        except (KeyboardInterrupt, Exception) as error:  # noqa: BLE001
            result["status"] = "failed"
            result["error"] = str(error) if isinstance(error, Failure) else type(error).__name__
        stream.write(json.dumps(result, indent=2, ensure_ascii=True) + "\n")
    print(result["status"], result.get("error", ""))
    return int(result["status"] == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
