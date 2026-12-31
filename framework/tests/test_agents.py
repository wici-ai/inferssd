"""Offline client discovery and lifecycle tests. No real account, server or model required."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from inferssd.app import agents
from inferssd.app.agents import Client, discovery, process, resolve_client
from inferssd.cli import main


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    work = tmp_path / "\u9879\u76ee & %HOME% ! test"
    work.mkdir()
    monkeypatch.chdir(work)
    for name in ("HOME", "USERPROFILE", "LOCALAPPDATA", "XDG_STATE_HOME", "INFERSSD_HOME"):
        monkeypatch.setenv(name, str(tmp_path / name))
    Path.home().mkdir()
    monkeypatch.setenv("INFERSSD_RESOURCES", str(tmp_path / "missing.json"))
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    # pytest can have a real controlling tty under -s. Only the pty test should take it.
    if sys.platform != "win32":
        monkeypatch.setattr(process.os, "isatty", lambda _: False)


def executable(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "nt" and path.suffix == ".exe":
        shutil.copyfile(sys.executable, path)
    else:
        path.write_bytes(b"fixture")
    path.chmod(0o755)
    return path


@pytest.mark.skipif(sys.platform != "win32", reason="Windows executable format")
@pytest.mark.parametrize("name", ["codex", "claude"])
def test_invalid_windows_client_fails_diagnosis(name, tmp_path, monkeypatch, capsys):
    malformed = executable(tmp_path / "bin" / (name + ".exe"))
    malformed.write_bytes(b"not a program")
    assert main(["doctor", "--agent", name, "--json"]) == 1
    checks = json.loads(capsys.readouterr().out)["checks"]
    assert [item["status"] for item in checks if item["id"] == "agent"] == ["fail"]
    valid = executable(tmp_path / "other" / malformed.name)
    monkeypatch.setenv("PATH", os.pathsep.join(map(str, [malformed.parent, valid.parent])))
    assert resolve_client(name).path == valid.resolve()
    assert not Path(os.environ["INFERSSD_HOME"]).exists()


@pytest.mark.parametrize("name", ["codex", "claude"])
def test_discovery_ignores_cwd_and_finds_explicit_executable(tmp_path, monkeypatch, name):
    filename = name + (".exe" if sys.platform == "win32" else "")
    executable(Path.cwd() / filename)
    executable(Path.cwd() / "tools" / filename)
    bad = ["", ".", "tools", str(Path.cwd()), str(Path.cwd() / "tools")]
    install = tmp_path / "bin"
    monkeypatch.setenv("PATH", os.pathsep.join([*bad, str(install)]))
    with pytest.raises(RuntimeError, match="PATH"):
        resolve_client(name)
    binary = executable(install / filename)
    assert resolve_client(name) == Client(name, binary.resolve())
    assert discovery.directories() == [install.resolve()]


def link_directory(link, target):
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


def test_directory_link_into_project_is_not_a_client(tmp_path):
    name = "codex.exe" if sys.platform == "win32" else "codex"
    executable(Path.cwd() / name)
    link_directory(tmp_path / "bin", Path.cwd())
    with pytest.raises(RuntimeError, match="Codex CLI"):
        resolve_client("codex")


def test_explicit_install_under_user_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    name = "codex.exe" if sys.platform == "win32" else "codex"
    executable(tmp_path / name)
    install = executable(tmp_path / "bin" / name)
    assert resolve_client("codex").path == install.resolve()


@pytest.mark.parametrize(
    "name,package,entry",
    [
        ("codex", "@openai/codex", "bin/codex.js"),
        ("claude", "@anthropic-ai/claude-code", "bin/claude.exe"),
    ],
)
def test_windows_discovery_checks_npm_layout(tmp_path, monkeypatch, name, package, entry):
    if sys.platform != "win32":
        from inferssd.platform.windows import win32

        monkeypatch.setattr(win32, "is_windows_executable", lambda path: True)
    monkeypatch.setattr(discovery.sys, "platform", "win32")
    root = (tmp_path / "bin").resolve()
    for extension in (".ps1", ".cmd", ".bat"):
        executable(root / (name + extension))
    base = root / "node_modules" / package
    binary = executable(base / entry)
    node = executable(root / "node.exe")
    manifest = base / "package.json"
    for metadata in (
        "invalid",
        json.dumps({"name": "other", "bin": {name: entry}}),
        json.dumps({"name": package, "bin": {name: "../" + entry}}),
        json.dumps({"name": package, "bin": entry}),
    ):
        manifest.write_text(metadata, encoding="utf-8")
        with pytest.raises(RuntimeError, match="trusted"):
            resolve_client(name)
    manifest.write_text(
        json.dumps({"name": package, "version": "1.2.3", "bin": {name: entry}}),
        encoding="utf-8",
    )
    client = resolve_client(name)
    assert client.path == binary
    assert client.version == "1.2.3"
    assert client.command() == ([str(node), str(binary)] if name == "codex" else [str(binary)])
    if os.name == "nt":
        launcher = node if name == "codex" else binary
        launcher.write_bytes(b"not a program")
        with pytest.raises(RuntimeError, match="trusted"):
            resolve_client(name)
    if name == "codex":
        node.unlink()
        with pytest.raises(RuntimeError, match="Codex CLI"):
            resolve_client(name)
    native = executable(root / (name + ".exe"))
    assert resolve_client(name).command() == [str(native)]


def test_windows_npm_refuses_redirected_entry(tmp_path, monkeypatch):
    root = (tmp_path / "bin").resolve()
    base = root / "node_modules" / "@openai" / "codex"
    executable(root / "codex.cmd")
    executable(root / "node.exe")
    target = executable(tmp_path / "outside" / "codex.js")
    base.mkdir(parents=True)
    (base / "package.json").write_text(
        json.dumps({"name": "@openai/codex", "bin": {"codex": "bin/codex.js"}}),
        encoding="utf-8",
    )
    link_directory(base / "bin", target.parent)
    monkeypatch.setattr(discovery.sys, "platform", "win32")
    with pytest.raises(RuntimeError, match="Codex CLI"):
        resolve_client("codex")


def fake_client(tmp_path, name, source):
    # Substitute an interpreter for the npm node executable so Windows exercises the actual
    # suspended launch, job assignment and argv handling without installing external tools.
    script = tmp_path / f"{name} & % !.py"
    script.write_text(source, encoding="utf-8")
    return Client(name, script, node=Path(sys.executable))


_CAPTURE = """
import json, os, sys
from pathlib import Path
record = {
    "argv": sys.argv[1:],
    "cwd": str(Path.cwd()),
    "home": os.environ["TEST_CLIENT_HOME"],
    "leaked": "private-sentinel" in os.environ.values(),
}
Path("result.json").write_text(json.dumps(record), encoding="utf-8")
"""


@pytest.mark.parametrize("name,code", [("codex", 0), ("claude", 7)])
def test_isolated_process_environment(tmp_path, monkeypatch, name, code):
    original = tmp_path / "personal"
    original.mkdir()
    settings = original / ("config.toml" if name == "codex" else "settings.json")
    settings.write_text("private-sentinel", encoding="utf-8")
    for key in ("CODEX_HOME", "CLAUDE_CONFIG_DIR"):
        monkeypatch.setenv(key, str(original))
    for key in (
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_CUSTOM_HEADERS",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_BASE_URL",
        "CLAUDE_CODE_OAUTH_TOKEN",
        "CLAUDE_CODE_MAX_CONTEXT_TOKENS",
        "CLAUDE_CODE_USE_BEDROCK",
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "CODEX_API_KEY",
        "CODEX_ACCESS_TOKEN",
        "OTEL_EXPORTER_OTLP_HEADERS",
        "HF_TOKEN",
        "NODE_OPTIONS",
        "HTTPS_PROXY",
    ):
        monkeypatch.setenv(key, "private-sentinel")
    client = fake_client(tmp_path, name, _CAPTURE + f"sys.exit({code})\n")
    model = '\u6a21\u578b "demo" & %HOME% ! $(whoami)'
    with agents._client_home(name) as home:
        env = agents._environment()
        assert "CODEX_HOME" not in env and "CLAUDE_CONFIG_DIR" not in env
        env["TEST_CLIENT_HOME"] = str(home)
        assert process.supervise(client.command() + [model], env, lambda: None) == code
    result = json.loads(Path("result.json").read_text(encoding="utf-8"))
    assert not result["leaked"]
    assert Path(result["cwd"]) == Path.cwd()
    assert Path(result["home"]) != original
    assert not Path(result["home"]).exists()
    assert os.environ["OPENAI_API_KEY"] == "private-sentinel"
    assert os.environ["CODEX_HOME"] == str(original)
    assert list(original.iterdir()) == [settings]
    assert settings.read_text() == "private-sentinel"
    assert result["argv"] == [model]


def test_parallel_sessions_have_different_homes():
    homes = set()
    ready = threading.Barrier(2, timeout=10)

    def check():
        with agents._client_home("codex") as home:
            homes.add(home)
            ready.wait()
            assert all(path.is_dir() for path in homes)
            ready.wait()

    with ThreadPoolExecutor(max_workers=2) as pool:
        calls = [pool.submit(check) for _ in range(2)]
        for call in calls:
            call.result()
    assert len(homes) == 2
    assert not any(path.exists() for path in homes)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows file sharing")
def test_cleanup_waits_for_open_files(monkeypatch):
    held = []
    delays = []

    def release(delay):
        delays.append(delay)
        if len(delays) == 2:
            held[0].close()

    monkeypatch.setattr(agents.time, "sleep", release)
    try:
        with agents._client_home("codex") as home:
            held.append((home / "busy").open("wb"))
        assert len(delays) == 2 and not home.exists()
    finally:
        for file in held:
            file.close()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows file sharing")
def test_cleanup_reports_persistent_lock(monkeypatch):
    delays = []
    monkeypatch.setattr(agents.time, "sleep", delays.append)
    try:
        with pytest.raises(PermissionError):
            with agents._client_home("codex") as home:
                held = (home / "busy").open("wb")
        assert 0 < sum(delays) < 2
    finally:
        held.close()


@pytest.mark.parametrize("failure", [KeyboardInterrupt, RuntimeError])
def test_service_loss_or_interrupt_reaps_client_and_helper(tmp_path, failure):
    # Each process holds a distinct port. Both must be released before the private session ends.
    script = """
import json, os, socket, subprocess, sys, time
from pathlib import Path
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    sock.listen()
    if "helper" not in sys.argv:
        subprocess.Popen([sys.executable, __file__, "helper"])
    name = "helper" if "helper" in sys.argv else "parent"
    Path(name).write_text(json.dumps([sock.getsockname()[1], os.environ["TEST_CLIENT_HOME"]]))
    time.sleep(30)
"""
    client = fake_client(tmp_path, "codex", script)
    ports = [Path("parent"), Path("helper")]

    def verify():
        if all(path.is_file() and path.stat().st_size for path in ports):
            raise failure("service lost")

    with pytest.raises(failure, match="service lost"):
        with agents._client_home(client.name) as home:
            env = agents._environment()
            env["TEST_CLIENT_HOME"] = str(home)
            process.supervise(client.command(), env, verify)
    for path in ports:
        port, home = json.loads(path.read_text())
        assert not Path(home).exists()
        with socket.socket() as check:
            check.bind(("127.0.0.1", port))


def test_supervision_waits_and_preserves_signal_exit(monkeypatch):
    results = iter([subprocess.TimeoutExpired("fake", 1), -2])
    verified = []

    class Child:
        def wait(self, timeout):
            result = next(results)
            if isinstance(result, BaseException):
                raise result
            return result

    monkeypatch.setattr(process.sys, "platform", "linux")
    assert process._watch(Child(), lambda: verified.append(True)) == 130
    assert verified == [True]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX controlling terminal")
def test_posix_client_gets_foreground_and_restores_terminal():
    import pty

    # Run the controller in a separate session so the test never changes pytest's tty.
    source = """
import fcntl, os, signal, sys, termios
from inferssd.app.agents.process import supervise
fcntl.ioctl(0, termios.TIOCSCTTY, 0)
original = termios.tcgetattr(0)
client = '''
import os, signal, sys, tty
assert os.isatty(0) and os.isatty(1)
assert input() == "probe"
assert os.tcgetpgrp(0) == os.getpgrp() == os.getpid()
tty.setraw(0)
os.kill(os.getpid(), signal.SIGTERM)
'''
code = supervise([sys.executable, "-c", client], dict(os.environ), lambda: None)
assert code == 128 + signal.SIGTERM, code
assert os.tcgetpgrp(0) == os.getpgrp()
assert termios.tcgetattr(0) == original
"""
    master, slave = pty.openpty()
    try:
        os.write(master, b"probe\n")
        result = subprocess.run(
            [sys.executable, "-c", source],
            env={**agents._environment(), "PYTHONPATH": str(Path(agents.__file__).parents[2])},
            stdin=slave,
            stdout=slave,
            stderr=subprocess.PIPE,
            start_new_session=True,
            timeout=15,
        )
        assert result.returncode == 0, result.stderr
    finally:
        os.close(slave)
        os.close(master)
