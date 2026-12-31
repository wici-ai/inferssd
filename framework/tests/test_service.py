"""Private chat cleanup and device ownership without model weights."""

from __future__ import annotations

import io
import json
import multiprocessing
import os
import signal
import threading
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from inferssd.app import command as app
from inferssd.app import service
from inferssd.cli import main
from inferssd.engine import command, owned
from inferssd.engine.core import NativeEffects
from inferssd.launch import typed_command
from inferssd.launch.typed import LOOPBACK
from inferssd.launch.types import LaunchInput, Resolution
from inferssd.platform.host import acquire_lock


def write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def state(tmp_path, monkeypatch):
    root = (tmp_path / "local \u76ee\u5f55").resolve()
    monkeypatch.setenv("INFERSSD_HOME", str(root))
    for name in ("HOME", "USERPROFILE", "XDG_STATE_HOME", "LOCALAPPDATA"):
        monkeypatch.setenv(name, str(tmp_path / name))
    return root / "state"


@contextmanager
def loopback(state, port=0):
    model = state.parent / "\u6a21\u578b" / "first-00001-of-00002.gguf"
    info = SimpleNamespace(
        model=model,
        status={},
        requests=[],
        posts=[],
        last_get=None,
        close=None,
        stream=b"data: [DONE]\n",
        responses={
            "/health": {"status": "ok"},
            "/props": {
                "model_alias": "\u6a21\u578b",
                "model_path": str(model),
                "default_generation_settings": {"n_ctx": 2048},
                "is_sleeping": True,
                "reasoning": {"can_turn_off": False, "efforts": ["low", "high"]},
            },
            "/v1/models": {"data": [{"id": "\u6a21\u578b", "meta": {"n_ctx_train": 65536}}]},
        },
    )

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def reply(self, body):
            self.send_response(info.status.get(self.path, 200))
            self.send_header("Content-Length", str(len(body)))
            if self.path in info.status:
                self.send_header("Location", f"http://{LOOPBACK}:{info.port}/redirect")
                self.send_header("Connection", "close")
            if self.path == info.close:
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            info.requests.append((self.path, self.client_address))
            if self.path == "/v1/models" and info.last_get:
                info.last_get()
            self.reply(json.dumps(info.responses.get(self.path)).encode())

        def do_POST(self):
            info.requests.append((self.path, self.client_address))
            info.posts.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.reply(info.stream)

    with ThreadingHTTPServer((LOOPBACK, port), Handler) as server:
        info.port = server.server_port
        thread = threading.Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        try:
            yield info
        finally:
            server.shutdown()
            thread.join()


def _native_launch(monkeypatch, *, race=None, fault=None):
    """Substitute model preparation and the guardian, retaining the controller and OS lock."""
    previous = signal.getsignal(signal.SIGINT)
    resources = app.EngineResources("fixture-server")
    monkeypatch.setattr(app, "deployment_for", lambda path: resources)
    monkeypatch.setattr(app, "memory_budget", lambda: 1 << 30)
    monkeypatch.setattr(typed_command, "read_resources", lambda path: resources)
    monkeypatch.setattr(typed_command, "inputs", lambda args: LaunchInput("", ()))
    monkeypatch.setattr(command, "io_uring_refusal", lambda: None)
    monkeypatch.setattr(command.Runtime, "characteristics", lambda self, spec: None)
    monkeypatch.setattr(NativeEffects, "port_busy", lambda self, port: False)
    monkeypatch.setattr(
        NativeEffects, "sleep", Mock(side_effect=AssertionError("unexpected retry"))
    )

    def resolve(self, *args, **kwargs):
        spec = self.configuration
        argv = (resources.binary, "-m", spec.model, "--host", LOOPBACK, "--port", str(spec.port))
        if race is not None:
            # Both CLI processes passed the advisory check. Neither has taken the lease yet.
            race.wait()
        return Resolution(argv, (), (), (), (), (), None, 0)

    def spawn(argv, **kwargs):
        directory = Path(argv[argv.index("--spec") + 1]).parent
        failed = fault == "exit"
        write(
            directory / "server-state.json", dict(pid=os.getpid(), returncode=1 if failed else None)
        )

        def wait(*, timeout):
            assert (directory / "STOP").is_file()
            receipt = {
                "status": "failed" if failed else "passed",
                "error": "server exited before a requested stop" if failed else None,
                "server": {"owned_processes_gone": True, "resource_scope_gone": True},
            }
            write(directory / "ownership.json", receipt)
            return int(failed)

        return SimpleNamespace(poll=lambda: None, wait=wait)

    def health(self, port):
        if race is not None:
            # Keep the winning lease until the other caller reports its failure.
            race.wait()
        if fault == "interrupt":
            handler = signal.getsignal(signal.SIGINT)
            assert handler is not previous
            handler(signal.SIGINT, None)
        return b'{"status":"loading"}' if fault else b'{"status":"ok"}'

    monkeypatch.setattr(command.Runtime, "resolve", resolve)
    monkeypatch.setattr(owned, "spawn_detached", spawn)
    monkeypatch.setattr(NativeEffects, "health", health)


def _assert_released(state):
    (runtime,) = (state / "runs").glob("*/runtime.json")
    trace = (runtime.parent / "controller-exit.jsonl").read_text(encoding="utf-8")
    events = [json.loads(line)["event"] for line in trace.splitlines()]
    assert events.count("owner_stop_begin") == events.count("owner_stop_done") == 1
    assert not list(state.glob("serve-*.json"))
    assert not (state / "runtime.stop").exists()
    lock = state / "runtime.lock"
    assert lock.is_file()
    os.close(acquire_lock(str(lock)))


@pytest.mark.parametrize(("fault", "code"), [("interrupt", 130), ("exit", 1)])
def test_chat_cleanup_during_model_load(state, monkeypatch, capsys, fault, code):
    model = state.parent / "model.gguf"
    model.parent.mkdir(parents=True)
    model.touch()
    _native_launch(monkeypatch, fault=fault)
    ready = Mock(side_effect=AssertionError("entered a session without a healthy model"))
    monkeypatch.setattr(service, "owned", ready)
    previous = signal.getsignal(signal.SIGINT)
    assert main(["chat", "-m", str(model), "-p", "ask"]) == code
    assert signal.getsignal(signal.SIGINT) is previous
    ready.assert_not_called()
    _assert_released(state)
    output = capsys.readouterr()
    assert output.out == ""
    if fault == "exit":
        assert "server exited before a requested stop" in output.err


def _race_chat(state, model, race):
    with pytest.MonkeyPatch.context() as patch, loopback(state) as info:
        _native_launch(patch, race=race)
        info.responses["/props"]["model_path"] = str(model)
        info.stream = b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n'
        errors, output = io.StringIO(), io.StringIO()
        with redirect_stderr(errors), redirect_stdout(output):
            code = main(["chat", "-m", str(model), "--port", str(info.port), "-p", "ask"])
        if code == 1:
            assert "held by another owned launch" in errors.getvalue()
            assert not info.requests and not output.getvalue()
            with pytest.raises(BlockingIOError):
                os.close(acquire_lock(str(state / "runtime.lock")))
            race.wait()
        else:
            assert code == 0 and len(info.posts) == 1, errors.getvalue()
            assert output.getvalue() == "ok\n"
            _assert_released(state)  # Before process exit can implicitly close a leaked lock.


def test_two_chat_processes_race_for_one_device(state):
    state.mkdir(parents=True)
    ctx = multiprocessing.get_context("spawn")
    race = ctx.Barrier(2, timeout=15)
    processes = []
    try:
        for name in ("one.gguf", "two.gguf"):
            model = state.parent / name
            model.touch()
            process = ctx.Process(target=_race_chat, args=(state, model, race))
            process.start()
            processes.append(process)
        for process in processes:
            process.join(timeout=30)
            assert process.exitcode == 0
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
    runs = list((state / "runs").iterdir())
    assert len(runs) == 2
    (loser,) = (run for run in runs if not (run / "runtime.json").exists())
    assert not (loser / "owner.log").exists()
    assert not (loser / "STOP").exists()
    (winner,) = (run for run in runs if (run / "runtime.json").exists())
    assert (winner / "STOP").is_file()
