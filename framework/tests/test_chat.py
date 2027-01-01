"""Interaction, history boundaries and launch routing for the public chat and start commands."""

import io
import json
import socket
import sys
from contextlib import contextmanager
from dataclasses import replace
from unittest.mock import Mock

import pytest

from inferssd.app import agents, command, hub, service, session
from inferssd.app.local_models import ModelOption
from inferssd.cli import main
from inferssd.engine import command as engine
from inferssd.launch.resources import EngineResources


@pytest.fixture
def ref(tmp_path, monkeypatch):
    monkeypatch.setenv("INFERSSD_HOME", str(tmp_path))
    model = tmp_path / "models" / "first.gguf"
    model.parent.mkdir()
    model.write_bytes(b"model")
    return service.ServiceRef("a" * 32, 37, "127.0.0.1", 18080, model, "Local", 8192, False)


def terminal(monkeypatch, *lines):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    prompts = iter(lines)

    def read():
        line = next(prompts)
        if isinstance(line, BaseException):
            raise line
        return line

    monkeypatch.setattr("builtins.input", read)


def stream(monkeypatch, *responses):
    requests = []
    replies = iter(responses)

    @contextmanager
    def post(ref, payload):
        requests.append(payload)
        answer = next(replies)
        if isinstance(answer, BaseException):
            raise answer
        if isinstance(answer, bytes):
            yield io.BytesIO(answer)
            return
        value = json.dumps({"choices": [{"delta": {"content": answer}}]}, ensure_ascii=False)
        yield io.BytesIO(
            b": keepalive\n\n"
            b'data: {"choices":[{"delta":{}}]}\n' + f"data:{value}\n\ndata: [DONE]\n".encode()
        )

    monkeypatch.setattr(service, "post", post)
    return requests


def test_transactional_history_and_commands(monkeypatch, ref, capsys):
    terminal(
        monkeypatch,
        "",
        "/retry",
        "/help",
        "/status",
        "q1",
        "q2",
        "/retry",
        "q3",
        "/reset",
        "q4",
        "/clear",
        " /literal ",
        "/quit",
    )
    monkeypatch.setattr(service, "verify", lambda value: value)
    requests = stream(monkeypatch, "a1", "a2", "replacement", "a3", "a4", "done")
    assert session.run(ref, None, 77) == 0
    assert [len(item["messages"]) for item in requests] == [1, 3, 3, 5, 1, 1]
    assert requests[1] == requests[2]
    assert requests[3]["messages"][-2] == {"role": "assistant", "content": "replacement"}
    assert requests[-1]["messages"] == [{"role": "user", "content": " /literal "}]
    assert all(item["stream"] and item["max_tokens"] == 77 for item in requests)
    output = capsys.readouterr()
    assert "No answer to retry" in output.err and "/quit" in output.err
    assert "attached" in output.err and "context per slot: 8192" in output.err
    assert output.out.splitlines() == ["a1", "a2", "replacement", "a3", "a4", "done"]


@pytest.mark.parametrize(
    "fault",
    [
        b'data: {"error":"busy"}\n',
        b"data: {\n",
        b"data: null\n",
        b'data: {"choices":[{"delta":{"content":"part"}}]}\n',
        b'data: {"choices":1}\n',
        b'data: {"choices":[{"delta":2}]}\n',
        b'data: {"choices":[{"delta":{"content":3}}]}\n',
        ConnectionResetError(),
    ],
)
def test_failed_turn_or_retry_does_not_change_history(monkeypatch, ref, fault, capsys):
    monkeypatch.setattr(service, "check_process", lambda current: None)
    terminal(monkeypatch, "one", "lost", "/retry", "next", EOFError())
    requests = stream(monkeypatch, "old", fault, fault, "new")
    assert session.run(ref, None, 32) == 0
    assert requests[2] == requests[0]
    assert [m["content"] for m in requests[3]["messages"]] == ["one", "old", "next"]
    assert capsys.readouterr().err.count("Answer incomplete") == 2


def test_single_turn_is_literal_and_streams_only_answer(monkeypatch, ref, capsys):
    monkeypatch.setattr(service, "attach", lambda port: ref)
    calls = stream(monkeypatch, "\u4f60\u597d", b"data: {")
    assert main(["chat", "--attach", "-p", "/exit", "-n", "16"]) == 0
    result = capsys.readouterr()
    assert result.out == "\u4f60\u597d\n" and not result.err
    assert calls[0]["messages"][0]["content"] == "/exit"
    assert calls[0]["max_tokens"] == 16
    assert main(["chat", "--attach", "-p", "two"]) == 1
    assert len(calls) == 2 and "incomplete" in capsys.readouterr().err


@pytest.mark.parametrize(
    "fault,code", [(KeyboardInterrupt(), 130), (service.ServiceError("changed"), 1)]
)
def test_lost_service_and_interrupt_end_session(monkeypatch, ref, fault, code):
    terminal(monkeypatch, "one", "must never be sent")
    monkeypatch.setattr(service, "attach", lambda port: ref)
    requests = stream(monkeypatch, fault)
    assert main(["chat", "--attach"]) == code
    assert len(requests) == 1


@pytest.mark.parametrize("stage", ["menu", "attached", "owned"])
def test_interrupt_before_first_prompt(monkeypatch, ref, stage, capsys):
    terminal(monkeypatch, KeyboardInterrupt())
    monkeypatch.setattr(command, "deployment_for", lambda path: EngineResources("test"))
    monkeypatch.setattr(command, "memory_budget", lambda: 1 << 30)
    monkeypatch.setattr(command, "_available", Mock())
    monkeypatch.setattr("inferssd.app.local_models.list_models", lambda *a, **kw: [])
    monkeypatch.setattr(service, "discover", lambda port: [ref])
    monkeypatch.setattr(service, "attach", lambda port: ref)
    monkeypatch.setattr(service, "owned", lambda run, port: replace(ref, port=port, owned=True))
    runtime = Mock()
    monkeypatch.setattr(engine, "Runtime", Mock(return_value=runtime))
    monkeypatch.setattr(engine, "io_uring_refusal", lambda: None)
    monkeypatch.setattr(engine, "specification", Mock())
    monkeypatch.setattr(engine.signal, "signal", Mock())
    requests = stream(monkeypatch)
    options = {"menu": [], "attached": ["--attach"], "owned": ["-m", str(ref.model_path)]}
    assert main(["chat", *options[stage]]) == 130
    output = capsys.readouterr()
    assert not requests and not output.out
    assert ("Select a model" if stage == "menu" else "Enter a message") in output.err
    if stage == "owned":
        assert "temporary" in output.err
        runtime.engine.return_value.stop.assert_called_once()
    else:
        runtime.engine.assert_not_called()
        assert not (command.data_directory() / "state").exists()


@pytest.mark.parametrize(
    "option",
    [
        ["--model-dir", "."],
        ["--main-gpu", "0"],
        ["--split-mode", "none"],
        ["--tensor-split", "1"],
        ["--set", "prefetch.depth=64"],
        ["--context", "512"],
        ["--settings", "file"],
        ["--draft-model", "off"],
        ["--layer-events"],
        ["--mmproj", "x"],
        ["--ple", "shard"],
        ["--machine", "file"],
        ["--reprofile"],
        ["--revision", "main"],
        ["--resources", "file"],
        ["-hff", "model.gguf"],
        ["--prompt-cache-mib", "32"],
        ["-m", "file"],
        ["-hf", "a/b"],
    ],
)
def test_attach_rejects_explicit_loading_before_probe(monkeypatch, tmp_path, option):
    monkeypatch.setenv("INFERSSD_HOME", str(tmp_path))
    monkeypatch.setattr(service, "attach", lambda port: pytest.fail("unexpected service probe"))
    with pytest.raises(SystemExit) as exc:
        main(["chat", "--attach", "-p", "hello", *option])
    assert exc.value.code == 2
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "option",
    [
        ["-n", "0"],
        ["--port", "65536"],
        ["--port", "0"],
        ["--context", "0"],
        ["--revision", "main"],
        ["-hff", "named.gguf"],
        ["--set", "bad"],
        ["--main-gpu", "-1"],
        ["--prompt-cache-mib", "0"],
        ["--machine", "file", "--reprofile"],
    ],
)
def test_invalid_loading_options_do_not_start(tmp_path, monkeypatch, option):
    monkeypatch.setenv("INFERSSD_HOME", str(tmp_path))
    with pytest.raises(SystemExit) as exc:
        main(["chat", "-m", "example.gguf", "-p", "Q", *option])
    assert exc.value.code == 2 and not list(tmp_path.iterdir())


@pytest.mark.parametrize("source", ["local", "hf"])
def test_new_chat_reuses_typed_launch(monkeypatch, ref, source):
    monkeypatch.setattr(command, "deployment_for", lambda path: EngineResources("test"))
    monkeypatch.setattr(command, "memory_budget", lambda: 48 << 30)
    monkeypatch.setattr(command, "_available", lambda port: None)
    download = Mock(return_value=hub.Download(ref.model_path))
    monkeypatch.setattr(command, "download", download)
    monkeypatch.setattr(service, "owned", lambda run, port: ref)
    requests = stream(monkeypatch, "answer")

    def launch(launch, inputs, *, session, show_receipt):
        assert launch.model == ref.model_path
        assert inputs.mode == "server" and not show_receipt
        assert launch.host == "127.0.0.1" and launch.port == 8080
        assert launch.shards == ["second.gguf"]
        assert launch.draft_model == "off" and launch.context == 1024
        assert launch.main_gpu == 0 and launch.overrides == ["prefetch.depth=8"]
        return session()

    monkeypatch.setattr(engine, "run_native", launch)
    args = (
        ["-m", str(ref.model_path)]
        if source == "local"
        else ["-hfr", "org/repo", "-hff", "one.gguf"]
    )
    assert (
        main(
            [
                "chat",
                *args,
                "-p",
                "hello",
                "--main-gpu",
                "0",
                "--ple",
                "second.gguf",
                "--draft-model",
                "off",
                "--context",
                "1024",
                "--set",
                "prefetch.depth=8",
            ]
        )
        == 0
    )
    assert len(requests) == 1
    if source == "hf":
        assert download.call_args.args[:2] == ("org/repo", "main")
        assert download.call_args.kwargs["filename"] == "one.gguf"
        assert download.call_args.kwargs["auto_projector"] is False
    else:
        download.assert_not_called()


def test_service_exit_mid_stream_ends_chat(monkeypatch, ref):
    terminal(monkeypatch, "first", "/quit")
    stream(monkeypatch, ConnectionResetError())
    monkeypatch.setattr(service, "attach", lambda port: ref)
    monkeypatch.setattr(service, "check_process", Mock(side_effect=service.ServiceError("gone")))
    assert main(["chat", "--attach"]) == 1


@pytest.mark.parametrize(
    "option,code",
    [
        (["--split-mode", "none", "--tensor-split", "1,1"], 2),
        (["--main-gpu", "0", "--split-mode", "layer"], 2),
        (["--tensor-split", "bad"], 2),
        (["--set", "unknown=1"], 2),
        (["--settings", "absent.ssd"], 1),
        (["--draft-model", "absent.gguf"], 1),
        (["--machine", "absent.json"], 1),
    ],
)
def test_reject_before_download(monkeypatch, tmp_path, option, code):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("INFERSSD_HOME", str(tmp_path))
    monkeypatch.setattr(command, "download", Mock(side_effect=AssertionError("downloaded")))
    args = ["chat", "-hf", "owner/repo", "-p", "q", *option]
    if code == 2:
        with pytest.raises(SystemExit) as exc:
            main(args)
        assert exc.value.code == 2
    else:
        assert main(args) == code
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("command_line", [["chat", "-p", "Q"], ["start", "codex"]])
@pytest.mark.parametrize(
    "option",
    [
        "--shard=-x",
        "--shard=",
        "--shard=,,",
        "--shard=a.gguf,b.gguf,",
        '--ple=a.gguf,""',
        '--shard="unterminated.gguf',
        "--set=--help",
        "--draft-model=",
        "--draft-model=--help",
        "--model-dir=",
        "--model-dir=--help",
        "--settings=",
        "--machine=--help",
        "--mmproj=",
        "--resources=",
        "--revision=",
    ],
)
def test_bad_loading_value_precedes_all_side_effects(tmp_path, monkeypatch, command_line, option):
    def unexpected(*args, **kwargs):
        pytest.fail("preflight or launch before validating loading arguments")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("INFERSSD_HOME", str(tmp_path))
    terminal(monkeypatch)
    monkeypatch.setattr(agents, "resolve_client", unexpected)
    monkeypatch.setattr(command, "_available", unexpected)
    monkeypatch.setattr(command, "download", unexpected)
    with pytest.raises(SystemExit) as exc:
        main([*command_line, "-hf", "owner/repo", option])
    assert exc.value.code == 2 and not list(tmp_path.iterdir())


def test_hub_destination_must_not_be_a_file(tmp_path, monkeypatch):
    monkeypatch.setenv("INFERSSD_HOME", str(tmp_path))
    destination = tmp_path / "models"
    destination.write_bytes(b"keep")
    monkeypatch.setattr(command, "_available", Mock(side_effect=AssertionError("lock check")))
    monkeypatch.setattr(command, "download", Mock(side_effect=AssertionError("downloaded")))
    args = ["chat", "-hf", "owner/repo", "-p", "Q", "--model-dir", str(destination)]
    assert main(args) == 1
    assert list(tmp_path.iterdir()) == [destination] and destination.read_bytes() == b"keep"


def test_loading_values_survive_nested_parser(tmp_path, monkeypatch, ref):
    monkeypatch.chdir(tmp_path)
    settings = tmp_path / "-settings.ssd"
    settings.write_text("inferssd-settings 1\n", encoding="utf-8")
    machine = tmp_path / "-machine.json"
    machine.write_text("{}", encoding="utf-8")
    shards = '"one, two.gguf",three.gguf'
    monkeypatch.setattr(command, "deployment_for", lambda path: EngineResources("test"))
    monkeypatch.setattr(command, "memory_budget", lambda: 48 << 30)
    monkeypatch.setattr(command, "_available", lambda port: None)

    def launch(args, inputs, *, session, show_receipt):
        assert args.settings.absolute() == settings
        assert args.machine.absolute() == machine
        assert args.shards == [shards, "./-extra.gguf"]
        assert args.overrides == ["prefetch.depth=8"]
        assert args.tensor_split == "-0,1"
        assert args.extra == []
        return 0

    monkeypatch.setattr(engine, "run_native", launch)
    assert (
        main(
            [
                "chat",
                "-m",
                str(ref.model_path),
                "-p",
                "test",
                "--settings",
                "./-settings.ssd",
                "--machine",
                "./-machine.json",
                "--set",
                "prefetch.depth=8",
                "--tensor-split=-0,1",
                "--shard",
                shards,
                "--ple",
                "./-extra.gguf",
            ]
        )
        == 0
    )


def test_busy_port_or_device_before_download(monkeypatch, ref):
    download = Mock(side_effect=AssertionError("unexpected download"))
    monkeypatch.setattr(command, "download", download)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        assert (
            main(["chat", "-hf", "org/repo", "-p", "q", "--port", str(listener.getsockname()[1])])
            == 1
        )
    state = command.data_directory() / "state"
    state.mkdir()
    lock = state / "runtime.lock"
    lock.touch()
    monkeypatch.setattr(command, "acquire_lock", Mock(side_effect=BlockingIOError()))
    assert main(["chat", "-hf", "org/repo", "-p", "q"]) == 1
    assert list(state.iterdir()) == [lock]
    download.assert_not_called()


def test_stop_request_is_respected_before_download(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("INFERSSD_HOME", str(tmp_path))
    monkeypatch.setattr(command, "download", Mock(side_effect=AssertionError("downloaded")))
    state = tmp_path / "state"
    state.mkdir()
    stop = state / "runtime.stop"
    stop.touch()
    assert main(["chat", "-hf", "example/model", "-p", "question"]) == 1
    assert "stop request" in capsys.readouterr().err
    assert list(state.iterdir()) == [stop]


@pytest.mark.parametrize("name", ["codex", "claude"])
@pytest.mark.parametrize("mode", ["reuse", "select", "attach"])
def test_client_routes_and_exit_status(monkeypatch, ref, name, mode):
    terminal(monkeypatch, "")
    client = agents.Client(name, ref.model_path)
    monkeypatch.setattr(agents, "resolve_client", lambda expected: client)
    monkeypatch.setattr(service, "verify", lambda target: target)
    monkeypatch.setattr(service, "check_process", lambda target: None)
    monkeypatch.setattr(service, "discover", lambda port: [ref] if mode == "reuse" else [])
    monkeypatch.setattr(service, "attach", lambda port: ref)
    monkeypatch.setattr(command, "_available", lambda port: None)
    monkeypatch.setattr(command, "deployment_for", lambda path: EngineResources("test"))
    monkeypatch.setattr(command, "memory_budget", lambda: 48 << 30)
    monkeypatch.setattr(
        "inferssd.app.local_models.list_models",
        lambda *a, **kw: [ModelOption(["first.gguf"], "Q4", 5, [])],
    )
    started = []

    def run_client(found, model_id, port, verify, *, n_ctx):
        verify()
        assert found == client and model_id == ref.model_id and port == ref.port and n_ctx == 8192
        return 7

    def launch(args, inputs, *, session, show_receipt):
        started.append(args.model)
        return session()

    monkeypatch.setattr(service, "owned", lambda run, port: ref)
    monkeypatch.setattr(agents, "run_client", run_client)
    monkeypatch.setattr(engine, "run_native", launch)
    args = ["--attach"] if mode == "attach" else []
    assert main(["start", name, *args]) == 7
    assert started == ([ref.model_path] if mode == "select" else [])
    assert (command.data_directory() / "state").exists() == (mode == "select")
