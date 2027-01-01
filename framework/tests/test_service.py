"""Loopback discovery and generation using the actual HTTP client, without model weights."""

from __future__ import annotations

import io
import json
import multiprocessing
import os
import shutil
import signal
import threading
import uuid
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from inferssd.app import command as app
from inferssd.app import service, session
from inferssd.cli import main
from inferssd.configuration.settings import host_platform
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


def records(state, port, model, *, publish=True):
    directory = state / "runs" / uuid.uuid4().hex
    directory.mkdir(parents=True)
    policy = dict(
        platform=host_platform(),
        lock_path=str(state / "runtime.lock"),
        stop_path=str(state / "runtime.stop"),
        memory_budget_bytes=1 << 30,
        minimum_memlock_bytes=0,
        cleanup_seconds=30,
    )
    write(
        directory / "runtime.json",
        dict(
            directory=str(directory),
            policy=policy,
            command_mode=False,
            argv=["server", "-m", str(model), "--host", LOOPBACK, "--port", str(port)],
        ),
    )
    write(directory / "server-state.json", dict(pid=os.getpid(), returncode=None))
    if publish:
        service.publish_ready(directory, port)
    return directory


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


@pytest.fixture
def live(state):
    with loopback(state) as info:
        info.run = records(state, info.port, info.model)
        info.index = state / f"serve-{info.port}.json"
        yield info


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


def test_publication_requires_healthy_standalone_engine(state, monkeypatch):
    port = 18080
    directory = records(state, port, state / "model.gguf", publish=False)
    index = state / f"serve-{port}.json"
    runtime = Mock()
    engine = runtime.engine.return_value
    engine.alive.return_value = False
    monkeypatch.setattr(command, "Runtime", Mock(return_value=runtime))
    monkeypatch.setattr(command, "io_uring_refusal", lambda: None)
    monkeypatch.setattr(command, "specification", Mock())
    monkeypatch.setattr(command.signal, "signal", Mock())
    monkeypatch.setattr(
        typed_command, "inputs", lambda args: SimpleNamespace(mode="server", extra=())
    )
    write(state / "policy.json", json.loads((directory / "runtime.json").read_text())["policy"])
    args = SimpleNamespace(
        execute=True,
        dry_run=False,
        platform=host_platform(),
        runtime_policy=state / "policy.json",
        port=port,
        result=None,
        output_dir=directory,
        host_facts=None,
        machine=None,
        reprofile=False,
    )
    publish = Mock(side_effect=lambda: service.publish_ready(directory, port))
    engine.ok = False
    with pytest.raises(RuntimeError, match="healthy"):
        typed_command.run(args, on_ready=publish)
    publish.assert_not_called()
    engine.ok = True
    assert (
        command.run_native(args, typed_command.inputs(args), session=lambda: 0, on_ready=publish)
        == 0
    )
    publish.assert_not_called()
    assert not index.exists()
    assert typed_command.run(args, on_ready=publish) == 0
    publish.assert_called_once()
    assert engine.stop.call_count == 3
    assert json.loads(index.read_bytes()) == dict(
        schema_version=1, host=LOOPBACK, port=port, run_id=directory.name
    )


def test_index_publish_failure_keeps_old_record(state, live, monkeypatch, capsys):
    old = live.index.read_bytes()
    monkeypatch.setattr(service, "save", Mock(side_effect=OSError("read-only")))
    service.publish_ready(live.run, live.port)
    assert "Warning" in capsys.readouterr().err
    assert live.index.read_bytes() == old


@pytest.mark.parametrize("host", [LOOPBACK, "0.0.0.0", "127.0.0.2"])
def test_only_loopback_serve_installs_publisher(state, monkeypatch, host):
    model = state.parent / "example.gguf"
    model.parent.mkdir(parents=True)
    model.touch()
    monkeypatch.setattr(app, "deployment_for", Mock())
    monkeypatch.setattr(app, "memory_budget", lambda: 1 << 30)
    run = Mock(return_value=0)
    monkeypatch.setattr(typed_command, "run", run)
    assert main(["serve", "-m", str(model), "--host", host, "--port", "17421"]) == 0
    index = state / "serve-17421.json"
    assert not index.exists()
    if host == LOOPBACK:
        run.call_args.kwargs["on_ready"]()
        assert json.loads(index.read_bytes())["run_id"] == run.call_args.args[0].output_dir.name
    else:
        assert run.call_args.kwargs.get("on_ready") is None


def test_private_session_not_discovered(state):
    with loopback(state) as info:
        run = records(state, info.port, info.model, publish=False)
        assert service.discover() == []
        with pytest.raises(service.ServiceError, match="inferssd serve"):
            service.attach(info.port)
        assert not info.requests
        ref = service.owned(run, info.port)
        assert ref.owned and service.verify(ref) == ref
        assert not list(state.glob("serve-*"))


def test_new_install_has_no_state_or_probe(state):
    assert service.discover() == service.discover(8080) == []
    with pytest.raises(service.ServiceError, match="inferssd serve"):
        service.attach(8080)
    assert not state.exists()


@pytest.mark.parametrize("marker", service.STOPPING + ("runtime.stop",))
def test_shutdown_never_probes_or_deletes(state, live, marker):
    path = (state if marker == "runtime.stop" else live.run) / marker
    path.touch()
    assert service.discover() == []
    with pytest.raises(service.ServiceError):
        service.attach(live.port)
    assert path.exists() and live.index.exists()
    assert not live.requests


@pytest.mark.parametrize(
    "file,change",
    [
        ("index", {"run_id": "../foreign"}),
        ("index", {"port": 0}),
        ("index", {"schema_version": True}),
        ("index", {"host": "0.0.0.0"}),
        ("index", {"unexpected": True}),
        ("runtime.json", {"directory": ".."}),
        ("runtime.json", {"policy": {}}),
        ("runtime.json", {"command_mode": True}),
        ("runtime.json", {"argv": ["server", "--host"]}),
        ("server-state.json", {"pid": True}),
        ("server-state.json", {"pid": os.getpid() + 1}),
        ("server-state.json", {"returncode": 0}),
    ],
)
def test_invalid_record_prevents_even_get(live, file, change):
    path = live.index if file == "index" else live.run / file
    write(path, {**json.loads(path.read_bytes()), **change})
    assert service.discover() == []
    with pytest.raises(service.ServiceError):
        service.attach(live.port)
    assert not live.requests and path.is_file()


@pytest.mark.parametrize("option,value", [("--host", "0.0.0.0"), ("--port", "0"), ("-m", "../x")])
def test_launch_arguments_must_describe_the_local_server(live, option, value):
    record = live.run / "runtime.json"
    runtime = json.loads(record.read_bytes())
    runtime["argv"][runtime["argv"].index(option) + 1] = value
    write(record, runtime)
    assert service.discover(live.port) == []
    assert not live.requests


def test_discovery_is_ordered_and_port_specific(state, live):
    with loopback(state) as second:
        records(state, second.port, second.model)
        assert [ref.port for ref in service.discover(live.port)] == [live.port]
        assert not second.requests
        assert [ref.port for ref in service.discover()] == sorted((live.port, second.port))


@pytest.mark.parametrize("status", [401, 503, 302])
def test_reject_probe_http_errors_without_following_redirects(live, status):
    live.status["/props"] = status
    with pytest.raises(service.ServiceError, match=str(status)):
        service.attach(live.port)
    assert [path for path, _ in live.requests] == ["/health", "/props"]


def test_no_credentials_or_proxy_needed_for_direct_probe(live, monkeypatch):
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.setenv("no_proxy", "")
    ref = service.attach(live.port)
    assert ref.is_sleeping and ref.n_ctx == 2048 and not ref.owned
    assert ref.model_path == live.model and ref.model_id == "\u6a21\u578b"
    props = live.responses["/props"]
    props["is_sleeping"] = False
    del props["default_generation_settings"]
    updated = service.verify(ref)
    assert updated.n_ctx is None and not updated.is_sleeping
    assert not live.posts


def test_expired_probe_does_not_generate(live, monkeypatch):
    monkeypatch.setattr(service, "PROBE_SECONDS", 0)
    with pytest.raises(service.ServiceError, match="timed out"):
        service.attach(live.port)
    assert not live.posts


def test_partial_reads_share_the_probe_deadline(live, monkeypatch):
    # Deliver one byte per simulated second, faster than any individual timeout.
    # A single /health response must not consume a fresh budget for every read.
    live.close = "/health"
    clock = SimpleNamespace(now=0.0)
    read = service._ProbeSocket.recv_into

    def slow_read(sock, buffer, nbytes=0, flags=0):
        size = read(sock, buffer, 1, flags)
        clock.now += 1
        return size

    monkeypatch.setattr(service, "time", SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(service._ProbeSocket, "recv_into", slow_read)
    with pytest.raises(service.ServiceError, match="timed out"):
        service.attach(live.port)
    assert clock.now == service.PROBE_SECONDS
    assert not live.posts


def test_guarded_stream_shares_checked_socket_and_keeps_server(state, live):
    ref = service.attach(live.port)
    payload = dict(messages=[{"role": "user", "content": "question"}], stream=True)
    with service.post(ref, payload) as response:
        assert list(response) == [b"data: [DONE]\n"]
    assert live.posts == [{**payload, "reasoning_effort": "low"}]
    assert [path for path, _ in live.requests[-4:]] == [
        "/health",
        "/props",
        "/v1/models",
        "/v1/chat/completions",
    ]
    assert len({address for _, address in live.requests[-4:]}) == 1
    assert service.attach(live.port) == ref
    assert not (state / "runtime.lock").exists()
    assert not (live.run / "STOP").exists()


def test_attach_cli_has_no_engine_side_effects(live, state, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail("tried to acquire or stop an engine")

    for name in ("download", "default_policy", "acquire_lock", "deployment_for"):
        monkeypatch.setattr(app, name, forbidden)
    monkeypatch.setattr(command, "run_native", forbidden)
    live.stream = (
        'data: {"choices":[{"delta":{"content":"\u4f60\u597d"}}]}\n\ndata: [DONE]\n'.encode()
    )
    before = set(state.rglob("*"))
    assert main(["chat", "--attach", "--port", str(live.port), "-p", "ask", "-n", "16"]) == 0
    assert capsys.readouterr().out == "\u4f60\u597d\n"
    assert live.posts == [
        {
            "messages": [{"role": "user", "content": "ask"}],
            "max_tokens": 16,
            "stream": True,
            "reasoning_effort": "low",
        }
    ]
    assert set(state.rglob("*")) == before
    assert service.attach(live.port).run_id == live.run.name


def test_same_name_directory_replacement_invalidates_reference(live):
    ref = service.attach(live.port)
    old = live.run.rename(live.run.with_name("previous"))
    shutil.copytree(old, live.run)
    with pytest.raises(service.ServiceError, match="changed"):
        service.check_process(ref)


@pytest.mark.parametrize("fault", ["alias", "model", "health", "closed", "replaced", "stopped"])
def test_lost_identity_does_not_post(live, fault):
    ref = service.attach(live.port)
    if fault == "alias":
        live.responses["/v1/models"]["data"][0]["id"] = "other"
    elif fault == "model":
        live.responses["/props"]["model_path"] = str(live.model.parent.parent / live.model.name)
    elif fault == "health":
        live.responses["/health"]["status"] = "loading"
    elif fault == "closed":
        live.close = "/v1/models"
    elif fault == "replaced":
        live.last_get = lambda: service.publish_ready(live.run.parent / uuid.uuid4().hex, live.port)
    else:
        live.last_get = lambda: (live.run / "STOP").touch()
    with pytest.raises(service.ServiceError):
        with service.post(ref, {"messages": []}):
            pytest.fail("sent prompt")
    assert not live.posts


def test_no_reconnect_during_a_turn(live):
    ref = service.attach(live.port)
    live.requests.clear()
    live.close = "/props"
    with pytest.raises(service.ServiceError):
        with service.post(ref, {"messages": []}):
            pytest.fail("unexpected reconnect")
    assert [path for path, _ in live.requests] == ["/health", "/props"]


def test_new_server_on_same_port_does_not_receive_history(state):
    with loopback(state) as first:
        records(state, first.port, first.model)
        ref = service.attach(first.port)
        with service.post(ref, {"messages": []}) as response:
            response.read()
    # New run, same PID, endpoint, model name and path.
    with loopback(state, first.port) as second:
        records(state, second.port, second.model)
        with pytest.raises(service.ServiceError, match="changed"):
            with service.post(ref, {"messages": [{"role": "user", "content": "old history"}]}):
                pytest.fail("replayed history")
        assert not second.requests


def test_busy_service_does_not_retry(live):
    live.status["/v1/chat/completions"] = 503
    ref = service.attach(live.port)
    with pytest.raises(RuntimeError, match="busy"):
        with service.post(ref, {"messages": []}):
            pytest.fail("accepted busy server")
    assert len(live.posts) == 1
    assert service.verify(ref) == ref


def test_two_sessions_keep_independent_histories_after_busy(live, monkeypatch, capsys):
    first = service.attach(live.port)

    def ask(question, answer):
        delta = {"choices": [{"delta": {"content": answer}}]}
        live.stream = f"data: {json.dumps(delta)}\n\ndata: [DONE]\n".encode()
        return question

    def second_inputs():
        yield ask("B1", "reply B1")
        live.status["/v1/chat/completions"] = 503
        yield "B busy"
        live.status.clear()
        yield ask("B2", "reply B2")
        yield "/exit"

    def first_inputs():
        yield ask("A1", "reply A1")
        # Keep A's conversation open while B uses the same slot, without racing input threads.
        with monkeypatch.context() as other:
            other.setattr("builtins.input", second_inputs().__next__)
            assert session.run(service.attach(live.port), None, 16) == 0
        yield ask("A2", "reply A2")
        yield "/exit"

    monkeypatch.setattr("builtins.input", first_inputs().__next__)
    assert session.run(first, None, 16) == 0
    assert [[m["content"] for m in post["messages"]] for post in live.posts] == [
        ["A1"],
        ["B1"],
        ["B1", "reply B1", "B busy"],
        ["B1", "reply B1", "B2"],
        ["A1", "reply A1", "A2"],
    ]
    output = capsys.readouterr()
    assert output.err.count("server is busy") == 1
    assert output.out.splitlines() == ["reply A1", "reply B1", "reply B2", "reply A2"]
    assert service.verify(first) == first
