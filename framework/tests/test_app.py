# SPDX-License-Identifier: Apache-2.0
"""Download, CLI-to-owned-runtime and terminal lifecycle contracts without weights."""

from __future__ import annotations

import errno
import io
import json
import os
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from inferssd.app import chat, command, hub
from inferssd.cli import main
from inferssd.engine import command as engine_command
from inferssd.platform.policy import Policy


def test_tested_quantizations_and_shards():
    files = [f"UD-Q4_K_XL/Muse-UD-Q4_K_XL-{n:05}-of-00002.gguf" for n in (1, 2)]
    names = files + ["Q8_0/Muse-Q8_0.gguf", "Muse-Q4_K_M.gguf"]
    assert hub.catalog_files(names, hub.MODELS[list(hub.MODELS)[1]]) == files
    assert hub.catalog_files(names, "q4_k_m") == ["Muse-Q4_K_M.gguf"]
    assert hub.catalog_files(names, "ud-q4_k_xl") == files
    with pytest.raises(ValueError, match="incomplete"):
        hub.catalog_files(files[:1], "UD-Q4_K_XL")
    assert hub.selection("other/model:Q4_K_M") == ("other/model", "Q4_K_M")
    assert hub.selection("other/model") == ("other/model", "")
    with pytest.raises(ValueError, match="owner/name"):
        hub.selection("../model")
    with pytest.raises(ValueError, match="unsafe"):
        hub.catalog_files(["../model-Q8_0.gguf"], "Q8_0")


def test_new_models_use_complete_quant_tokens_and_ignore_projectors():
    flash = "bartowski/Qwen3.8-Flash-Next-GGUF"
    gemma = "google/gemma-4-E4B-it-qat-q4_0-gguf"
    assert hub.MODELS[flash] == "IQ4_XS"
    assert hub.MODELS[gemma] == "Q4_0"
    model = "gemma-4-E4B_q4_0-it.gguf"
    assert hub.catalog_files([model, "gemma-4-E4B-it-mmproj.gguf"], "Q4_0") == [model]
    with pytest.raises(ValueError, match="no Q4_0"):
        hub.catalog_files(["Q4_0/gemma-4-E4B-Q4_0_4_8.gguf"], "Q4_0")


@pytest.mark.parametrize("name", ["NUL.gguf", ".. /model.gguf", "shards /model.gguf"])
def test_download_rejects_paths_windows_can_reinterpret(name, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    with pytest.raises(ValueError, match="cannot be stored on Windows"):
        hub.check_filename(name)


@pytest.fixture
def fake_hub(monkeypatch):
    names = [f"Model-Q8_0-{n:05}-of-00002.gguf" for n in (1, 2)]
    info = SimpleNamespace(
        sha="a" * 40,
        siblings=[SimpleNamespace(rfilename=name, size=4) for name in names],
    )
    api = Mock()
    api.model_info.return_value = info

    def fetch(**kwargs):
        for name in kwargs["allow_patterns"]:
            (kwargs["local_dir"] / name).write_bytes(b"GGUF")

    snapshot = Mock(side_effect=fetch)
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(
            HfApi=lambda: api,
            snapshot_download=snapshot,
        ),
    )
    monkeypatch.setattr(hub.shutil, "disk_usage", lambda _: SimpleNamespace(free=10 * 1024**3))
    monkeypatch.setattr(hub, "native_plan", Mock(return_value=(names, [])))
    return api, snapshot


def test_download_pins_revision_and_reuses_local_files(tmp_path, fake_hub, monkeypatch):
    api, snapshot = fake_hub
    repo = next(iter(hub.MODELS))
    first = hub.download(repo, "main", tmp_path, binary="engine").model
    hub.native_plan.assert_called_once_with(
        "engine", snapshot.call_args.kwargs["allow_patterns"], "", first.name, True
    )
    assert first.name.endswith("00001-of-00002.gguf")
    assert first.read_bytes() == b"GGUF"
    assert snapshot.call_args.kwargs["revision"] == "a" * 40
    assert len(snapshot.call_args.kwargs["allow_patterns"]) == 2
    monkeypatch.setattr(hub.shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
    assert (
        hub.download(repo, "main", tmp_path, binary="engine").model == first
    )  # no extra disk needed
    first.unlink()
    with pytest.raises(ValueError, match="not enough SSD"):
        hub.download(repo, "main", tmp_path, binary="engine")
    assert snapshot.call_count == 2
    api.model_info.assert_called_with(repo, revision="main", files_metadata=True)


def test_a_new_commit_keeps_the_model_directory(tmp_path, fake_hub):
    api, _ = fake_hub
    repo = next(iter(hub.MODELS))
    first = hub.download(repo, "main", tmp_path, binary="engine")
    api.model_info.return_value.sha = "b" * 40
    assert hub.download(repo, "main", tmp_path, binary="engine") == first


@pytest.mark.parametrize("commit", [None, 123, "main", "../invalid"])
def test_download_requires_a_commit_string(tmp_path, fake_hub, commit):
    api, snapshot = fake_hub
    api.model_info.return_value.sha = commit
    with pytest.raises(ValueError, match="pinned commit"):
        hub.download(next(iter(hub.MODELS)), "main", tmp_path, binary="engine")
    snapshot.assert_not_called()


def test_download_never_launches_with_partial_shards(tmp_path, fake_hub):
    _, snapshot = fake_hub
    snapshot.side_effect = lambda **_: None
    with pytest.raises(ValueError, match="download incomplete"):
        hub.download(next(iter(hub.MODELS)), "main", tmp_path, binary="engine")


def test_catalog_ambiguity_refuses_before_native_selection_or_download(tmp_path, fake_hub):
    api, snapshot = fake_hub
    repo = next(iter(hub.MODELS))
    tag = hub.MODELS[repo]
    names = [f"other-{tag}.gguf", f"tested-{tag}.gguf"]
    api.model_info.return_value.siblings = [SimpleNamespace(rfilename=n, size=4) for n in names]
    with pytest.raises(ValueError, match="ambiguous GGUF selection"):
        hub.download(repo, "main", tmp_path, binary="engine")
    hub.native_plan.assert_not_called()
    snapshot.assert_not_called()

    hub.native_plan.return_value = ([names[1]], [])
    selected = hub.download(repo, "main", tmp_path, binary="engine", filename=names[1])
    assert selected.model.name == names[1]
    hub.native_plan.assert_called_once_with("engine", names, "", names[1], True)


def test_projector_follows_the_selected_model_and_can_be_disabled(tmp_path, fake_hub):
    api, snapshot = fake_hub
    names = ["variant/Model-Q8_0.gguf", "variant/mmproj-Q8_0.gguf", "mmproj-F16.gguf"]
    api.model_info.return_value.siblings = [SimpleNamespace(rfilename=n, size=4) for n in names]

    def fetch(**kwargs):
        for name in kwargs["allow_patterns"]:
            target = kwargs["local_dir"] / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"GGUF")

    snapshot.side_effect = fetch
    hub.native_plan.side_effect = [([names[0]], [names[1]]), ([names[0]], [])]
    downloaded = hub.download("example/model", "refs/pr/2", tmp_path, binary="engine")
    assert downloaded.projector == downloaded.model.with_name("mmproj-Q8_0.gguf")
    assert snapshot.call_args.kwargs["allow_patterns"] == names[:2]
    assert (
        hub.download(
            "example/model", "main", tmp_path, binary="engine", auto_projector=False
        ).projector
        is None
    )
    assert snapshot.call_args.kwargs["allow_patterns"] == names[:1]


def test_generic_hub_selection_uses_native_command(monkeypatch):
    names = ["model-Q8_0.gguf", "model-F16.gguf", "mmproj-Q8_0.gguf"]
    runner = Mock(
        return_value=SimpleNamespace(
            returncode=0,
            stdout=json.dumps({"model": [names[0]], "projector": [names[2]]}),
        )
    )
    monkeypatch.setattr(hub, "run_captured", runner)
    assert hub.native_plan("engine", names, "", "", True) == ([names[0]], [names[2]])
    assert runner.call_args.args == (["engine", "--ssd-hub-plan"],)
    assert json.loads(runner.call_args.kwargs["input_text"]) == {
        "files": names,
        "filename": "",
        "quant": "",
        "auto_projector": True,
    }


def test_native_hub_selector_on_the_packaged_entry_point():
    binary = os.environ.get("INFERSSD_TEST_HUB_SERVER")
    if not binary:
        pytest.skip("set INFERSSD_TEST_HUB_SERVER to a built InferSSD server")
    model = [f"variant/Model-Q8_0-{n:05}-of-00002.gguf" for n in (1, 2)]
    projector = [f"variant/mmproj-Q8_0-{n:05}-of-00002.gguf" for n in (1, 2)]
    files = [model[1], "mmproj-F16.gguf", model[0], projector[1], projector[0], "Model-F16.gguf"]
    assert hub.native_plan(binary, files, "", "", True) == (model, projector)
    assert hub.native_plan(binary, files, "F16", model[1], False) == (model, [])
    assert hub.native_plan(binary, files, "F16", "", False) == (["Model-F16.gguf"], [])
    with pytest.raises(ValueError, match="incomplete GGUF shard set"):
        hub.native_plan(binary, files[1:], "Q8_0", "", True)


@pytest.fixture
def ready_app(tmp_path, monkeypatch):
    monkeypatch.setenv("INFERSSD_HOME", str(tmp_path))
    resources = tmp_path / "engine.json"
    resources.write_text("{}")
    monkeypatch.setenv("INFERSSD_RESOURCES", str(resources))
    binary = tmp_path / "server"
    binary.write_text("#!/bin/sh\nexit 0\n")
    binary.chmod(0o755)
    monkeypatch.setattr(
        command,
        "read_resources",
        lambda _: SimpleNamespace(
            binary=str(binary),
            templates=(),
            platform="darwin",
        ),
    )
    monkeypatch.setattr(command, "physical_memory", lambda: 48 << 30)
    monkeypatch.setattr(sys, "platform", "darwin")
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUF")
    return model


def test_serve_reuses_owned_launch_and_policy(ready_app, monkeypatch):
    launch = Mock(return_value=0)
    monkeypatch.setattr(command.typed_command, "run", launch)
    assert (
        main(
            [
                "serve",
                "-m",
                str(ready_app),
                "--port",
                "8181",
                "--split-mode",
                "layer",
                "--tensor-split",
                "1,2",
            ]
        )
        == 0
    )
    args = launch.call_args.args[0]
    assert args.execute and args.model == ready_app
    assert args.port == 8181 and args.host == "127.0.0.1"
    assert args.split_mode == "layer" and args.tensor_split == "1,2"
    policy = json.loads(args.runtime_policy.read_text())
    assert policy["memory_budget_bytes"] == 48 << 30
    assert "host_reserve_bytes" not in policy and "runtime_seconds" not in policy
    assert not args.output_dir.exists()  # owned runtime reserves it


def test_serve_listens_on_the_given_host(ready_app, monkeypatch, capsys):
    launch = Mock(return_value=0)
    monkeypatch.setattr(command.typed_command, "run", launch)
    assert main(["serve", "-m", str(ready_app), "--host", "0.0.0.0"]) == 0
    assert launch.call_args.args[0].host == "0.0.0.0"
    assert "http://127.0.0.1:8080/v1" in capsys.readouterr().err


def test_a_host_that_is_not_an_ipv4_address_fails_before_download(ready_app, monkeypatch):
    download = Mock()
    monkeypatch.setattr(command, "download", download)
    with pytest.raises(SystemExit):
        main(["serve", "-hf", next(iter(hub.MODELS)), "--host", "localhost"])
    download.assert_not_called()


def test_hf_and_chat_share_owned_launch(ready_app, monkeypatch):
    download = Mock(return_value=hub.Download(ready_app))
    monkeypatch.setattr(command, "download", download)
    monkeypatch.setattr(chat, "chat", Mock(return_value=0))

    def launch(args, inputs, *, session):
        assert args.model == ready_app
        assert inputs.mode == "server"
        return session()

    monkeypatch.setattr(engine_command, "run_native", launch)
    repo = "example/model:q5_k_m"
    assert main(["cli", "-hf", repo, "-p", "Hello", "-n", "20"]) == 0
    download.assert_called_once()
    chat.chat.assert_called_once_with(8080, "Hello", 20)


def test_serve_passes_the_hub_file_and_projector_to_the_owned_launch(ready_app, monkeypatch):
    projector = ready_app.with_name("mmproj.gguf")
    projector.write_bytes(b"GGUF")
    download = Mock(return_value=hub.Download(ready_app, projector))
    launch = Mock(return_value=0)
    monkeypatch.setattr(command, "download", download)
    monkeypatch.setattr(command.typed_command, "run", launch)
    assert main(["serve", "-hfr", "other/model", "-hff", "a/model.gguf", "--no-ssd-experts"]) == 0
    assert download.call_args.kwargs == {
        "binary": str(ready_app.with_name("server")),
        "filename": "a/model.gguf",
        "auto_projector": True,
    }
    assert launch.call_args.args[0].mmproj == projector
    assert launch.call_args.args[0].no_ssd_experts


@pytest.mark.parametrize("flag", ["--embedding", "--reranking"])
def test_serve_forwards_the_requested_api_mode(ready_app, monkeypatch, flag):
    launch = Mock(return_value=0)
    monkeypatch.setattr(command.typed_command, "run", launch)
    assert main(["serve", "-m", str(ready_app), flag]) == 0
    assert command.typed_command.inputs(launch.call_args.args[0]).extra == (flag,)


@pytest.mark.parametrize("flag", ["--model-draft", "--spec-draft-model"])
def test_serve_forwards_a_local_draft_model(ready_app, monkeypatch, flag):
    draft = ready_app.with_name("draft model.gguf")
    draft.write_bytes(b"GGUF")
    launch = Mock(return_value=0)
    monkeypatch.setattr(command.typed_command, "run", launch)
    assert main(["serve", "-m", str(ready_app), flag, str(draft)]) == 0
    assert command.typed_command.inputs(launch.call_args.args[0]).extra == (
        "--spec-draft-model",
        str(draft),
    )


def test_generic_hf_model_reuses_the_native_owned_launch(ready_app, monkeypatch):
    launch = Mock(return_value=0)
    download = Mock(return_value=hub.Download(ready_app))
    monkeypatch.setattr(command.typed_command, "run", launch)
    monkeypatch.setattr(command, "download", download)
    assert (
        main(
            [
                "serve",
                "-hf",
                "owner/model:q8_0",
                "-hff",
                "sub dir/model.gguf",
                "--embedding",
                "--no-mmproj",
                "--context",
                "512",
            ],
        )
        == 0
    )
    download.assert_called_once()
    assert download.call_args.args[:2] == ("owner/model:q8_0", "main")
    assert download.call_args.kwargs == {
        "binary": str(ready_app.with_name("server")),
        "filename": "sub dir/model.gguf",
        "auto_projector": False,
    }
    args = launch.call_args.args[0]
    assert args.model == ready_app and args.context == 512
    assert args.mmproj is None
    assert command.typed_command.inputs(args).extra == ("--embedding",)


def test_explicit_weight_cap_reaches_the_owned_launch(ready_app, monkeypatch):
    launch = Mock(return_value=0)
    monkeypatch.setattr(command.typed_command, "run", launch)

    assert main(["serve", "-m", str(ready_app), "--ssd-weight-budget-mib", "64"]) == 0

    args = launch.call_args.args[0]
    assert args.ssd_weight_budget_mib == 64


def test_missing_engine_fails_before_download(tmp_path, monkeypatch):
    monkeypatch.setenv("INFERSSD_RESOURCES", str(tmp_path / "missing.json"))
    download = Mock()
    monkeypatch.setattr(command, "download", download)
    with pytest.raises(SystemExit):
        main(["serve", "-hf", next(iter(hub.MODELS))])
    download.assert_not_called()


def test_default_policy_leaves_memory_to_the_engine(tmp_path):
    policy = Policy.read(command.default_policy(tmp_path))
    assert policy.memory_budget_bytes == command.physical_memory()
    assert policy.host_reserve_bytes is None
    assert policy.max_compressor_growth_bytes is None
    assert policy.max_swap_growth_bytes is None
    assert policy.runtime_seconds is None


@pytest.mark.parametrize(
    "booted,cgroup,budget",
    [
        (False, ("1073741824", "0"), 1 << 30),  # a container: its memory limit
        (False, ("max", "0"), 7),  # an unbounded one, which the launch refuses
        (True, ("1073741824", "0"), 7),  # systemd makes a scope of the whole machine
    ],
)
def test_a_container_budget_is_its_memory_limit(tmp_path, monkeypatch, booted, cgroup, budget):
    systemd = tmp_path / "systemd"
    if booted:
        systemd.mkdir()
    monkeypatch.setattr(command, "SYSTEMD", str(systemd))
    monkeypatch.setattr(command.sys, "platform", "linux")
    monkeypatch.setattr(command, "scope_memory", lambda _read: cgroup)
    monkeypatch.setattr(command, "physical_memory", lambda: 7)
    assert command.memory_budget() == budget


def test_native_launch_names_a_refused_io_uring(tmp_path, monkeypatch):
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(dict(command.default_policy(tmp_path), platform="linux")))
    args = SimpleNamespace(
        result=None,
        host_facts=None,
        runtime_policy=path,
        output_dir=tmp_path / "run",
        port=8080,
        platform="linux",
        machine=None,
        reprofile=False,
    )
    monkeypatch.setattr(engine_command.sys, "platform", "linux")
    monkeypatch.setattr(engine_command, "io_uring_refusal", lambda: errno.EPERM)
    monkeypatch.setattr(engine_command, "Runtime", Mock(side_effect=AssertionError("launched")))
    with pytest.raises(ValueError, match="--security-opt seccomp=unconfined"):
        engine_command.run_native(args, SimpleNamespace(mode="server", extra=()))


@pytest.mark.parametrize("outcome", [0, RuntimeError("request failed"), KeyboardInterrupt()])
def test_session_always_stops_owned_server(tmp_path, monkeypatch, outcome):
    policy = command.default_policy(tmp_path)
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(policy))
    args = SimpleNamespace(
        result=None,
        host_facts=None,
        runtime_policy=path,
        output_dir=tmp_path / "run",
        port=8080,
        platform=policy["platform"],
        machine=None,
        reprofile=False,
    )
    engine = Mock(ok=True)
    runtime = Mock()
    runtime.engine.return_value = engine
    monkeypatch.setattr(engine_command, "Runtime", Mock(return_value=runtime))
    monkeypatch.setattr(engine_command, "specification", lambda *a, **kw: None)
    monkeypatch.setattr(engine_command.signal, "signal", Mock())
    session = (
        Mock(side_effect=outcome) if isinstance(outcome, BaseException) else Mock(return_value=0)
    )
    inputs = SimpleNamespace(mode="server", extra=())
    if isinstance(outcome, RuntimeError):
        with pytest.raises(RuntimeError, match="request failed"):
            engine_command.run_native(args, inputs, session=session)
    else:
        assert engine_command.run_native(args, inputs, session=session) == (
            130 if isinstance(outcome, KeyboardInterrupt) else 0
        )
    engine.stop.assert_called_once()


def _chat_server(monkeypatch, reasoning):
    stream = b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\ndata: [DONE]\n'
    props = json.dumps({"reasoning": reasoning}).encode()
    opener = Mock()
    opener.open.side_effect = lambda target, **kw: io.BytesIO(
        props if isinstance(target, str) else stream
    )
    monkeypatch.setattr(chat.urllib.request, "build_opener", lambda _: opener)
    return opener


def _chat_requests(opener):
    return [
        json.loads(call.args[0].data)
        for call in opener.open.call_args_list
        if not isinstance(call.args[0], str)
    ]


def test_terminal_stream_and_clear(monkeypatch, capsys):
    opener = _chat_server(
        monkeypatch, {"can_turn_off": True, "efforts": ["high"], "default_effort": "high"}
    )
    prompts = iter(["one", "/clear", "two", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(prompts))
    assert chat.chat(8080, None, 16) == 0
    requests = _chat_requests(opener)
    assert requests[1]["messages"] == [{"role": "user", "content": "two"}]
    assert requests[1]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "reasoning_effort" not in requests[1]
    assert "hello" in capsys.readouterr().out


def test_terminal_takes_the_least_effort_of_a_template_that_always_thinks(monkeypatch):
    opener = _chat_server(
        monkeypatch,
        {
            "can_turn_off": False,
            "efforts": ["low", "medium", "high", "xhigh"],
            "default_effort": "xhigh",
        },
    )
    assert chat.chat(8080, "hi", 16) == 0
    [request] = _chat_requests(opener)
    assert request["reasoning_effort"] == "low"
    assert "chat_template_kwargs" not in request


def test_truncated_stream_is_an_error(monkeypatch):
    opener = Mock()
    opener.open.return_value = io.BytesIO(b'data: {"choices":[]}\n')
    monkeypatch.setattr(chat.urllib.request, "build_opener", lambda _: opener)
    with pytest.raises(RuntimeError, match="before completing"):
        chat.completion(8080, [], 16)


@pytest.mark.parametrize("mode", ["serve", "cli"])
@pytest.mark.parametrize("option", ["--shard", "--ple"])
def test_extra_shards_reach_owned_launch(ready_app, monkeypatch, mode, option):
    launch = Mock(return_value=0)
    monkeypatch.setattr(command.typed_command, "run", launch)
    monkeypatch.setattr(engine_command, "run_native", launch)
    monkeypatch.chdir(ready_app.parent)
    for name in ("table with spaces.gguf", "a.gguf", "b.gguf"):
        ready_app.with_name(name).write_bytes(b"GGUF")
    table = str(ready_app.with_name("table with spaces.gguf"))
    assert main([mode, "-m", str(ready_app), option, table, option, "a.gguf,b.gguf"]) == 0
    args = launch.call_args.args[0]
    assert args.shards == [table, "a.gguf,b.gguf"]
