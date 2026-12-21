"""Typed launch commands for every platform and profile, frozen as goldens.

Canned host facts stand in for each target host, so every platform's command
renders here with that platform's own paths; the resolver touches no file.
"""

import argparse
import json
import sys
from functools import partial
from pathlib import Path

import pytest

from inferssd.configuration.settings import host_platform
from inferssd.launch import typed_command
from inferssd.launch.prepare import prepare
from inferssd.launch.typed import LaunchSpec, resolve_typed
from inferssd.launch.types import LaunchInput, Reply, Threads

GOLDENS = json.loads((Path(__file__).parent / "fixtures/launch-platform-goldens.json").read_text())


def golden(name):
    return next(item for item in GOLDENS if item["case"]["name"] == name)


def _resolve_case(case, *, mmproj=None, extra=(), environment=(), extra_files=()):
    files, written = set(case["files"]) | set(extra_files), {}

    def observe(fact):
        name, arguments = fact.name, fact.arguments
        if name == "resolved_path":
            return Reply(arguments[0])
        if name in ("is_file", "is_executable"):
            return Reply(arguments[0] in files)
        if name == "read_text":
            return Reply(case["settings"])
        if name == "mkdir":
            return Reply()
        if name == "write_exclusive":
            written[arguments[0]] = arguments[1]
            return Reply()
        if name == "engine_gpu_backends":
            # As a recorded launch: an engine whose GPU backends a case leaves out is unknown.
            return Reply(case["host"].get(name))
        return Reply(case["host"][name])

    pools = case["threads"]
    spec = LaunchSpec(
        case["model"],
        8080,
        case["settings_file"],
        tuple((key, value) for key, value in case["overrides"]),
        threads=Threads(pools.get("decode"), pools.get("batch"), tuple(pools.get("cpus", ()))),
        mmproj=mmproj,
    )
    result = prepare(
        LaunchInput(case["repo"], tuple(environment), tuple(extra), case["profile"]),
        resolver=partial(
            resolve_typed,
            spec=spec,
            platform=case["platform"],
            directory=case["directory"],
            memory=16 << 30,
        ),
        observe=observe,
        emit=lambda _: None,
    )
    return result, written


def render(case):
    result, written = _resolve_case(case)
    assert result.code == 0 and not result.assigned_environment
    return {"argv": list(result.argv), "scope": list(result.scope), "settings": written}


@pytest.mark.parametrize("expected", GOLDENS, ids=lambda item: item["case"]["name"])
def test_typed_launch_command_matches_golden(expected):
    assert render(expected["case"]) == {key: expected[key] for key in ("argv", "scope", "settings")}


def test_windows_qwen4exp_command_uses_the_model_template_and_settings_envelope():
    expected = golden("windows-qwen4exp")
    argv, case = expected["argv"], expected["case"]
    assert argv[:3] == [
        "C:\\inferssd\\build-x64-windows-llvm-release\\bin\\inferssd-server.exe",
        "-m",
        case["model"],
    ]
    # The GGUF's own chat template; Flash Attention keeps the server's auto choice.
    assert "--chat-template-file" not in argv and "-fa" not in argv
    # No scope: host.budget_mib reaches the server through its settings file, as given.
    assert expected["scope"] == [] and not any(word.startswith("--ssd-host") for word in argv)
    settings = expected["settings"]["C:\\inferssd\\runs\\qwen4exp\\settings.ssd"]
    assert "host.budget_mib = 14336" in settings and json.dumps(case["shards"]) in settings


def test_windows_passes_cli_settings_and_pins_threads():
    argv = golden("windows-dsv")["argv"]
    assert argv[argv.index("--ssd-host-budget-mib") + 1] == "14336"
    assert argv[argv.index("-C") + 1] == argv[argv.index("-Cb") + 1] == "0xf"
    template = argv[argv.index("--chat-template-file") + 1]
    assert template == "C:\\inferssd\\engine\\models\\templates\\deepseek-ai-DeepSeek-V4.1.jinja"


def test_linux_qwen4exp_keeps_the_linux_launch():
    expected = golden("linux-qwen4exp")
    assert "--chat-template-file" not in expected["argv"]
    assert "-fa" not in expected["argv"] and "MemoryMax=17179869184" in expected["scope"]


@pytest.mark.parametrize(
    "host,expected", [("linux", "linux"), ("darwin", "darwin"), ("win32", "windows")]
)
def test_platform_options_default_to_this_host(monkeypatch, host, expected):
    monkeypatch.setattr(sys, "platform", host)
    assert host_platform() == expected
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command")
    typed_command.add_command(commands)
    words = ["launch", "--dry-run", "--model", "model.gguf", "--runtime-policy", "policy.json"]
    assert parser.parse_args(words).platform == expected


def test_windows_owned_execution_reaches_the_owned_runtime(tmp_path, monkeypatch):
    from inferssd.engine import command as engine

    monkeypatch.chdir(tmp_path)
    calls = []
    monkeypatch.setattr(engine, "run_native", lambda args, _: calls.append(args.platform) or 0)
    command = ["--execute", "--platform", "windows", "--model", "model.gguf"]
    command += ["--runtime-policy", "policy.json", "--output-dir", "run"]
    assert typed_command.main(command) == 0
    assert calls == ["windows"] and not list(tmp_path.iterdir())


def test_mmproj_is_forwarded_to_server_and_validated():
    expected = golden("windows-qwen4exp")
    case = expected["case"]
    projector = "C:\\inferssd\\models\\mmproj-F16.gguf"

    result, _ = _resolve_case(case, mmproj=projector, extra_files=[projector])
    assert result.code == 0
    argv = list(result.argv)
    idx = argv.index("--mmproj")
    assert argv[idx + 1] == projector
    assert argv[:idx] + argv[idx + 2 :] == expected["argv"]

    with pytest.raises(ValueError, match="missing mmproj GGUF file"):
        _resolve_case(case, mmproj=projector)

    with pytest.raises(ValueError, match="--mmproj requires a GGUF file path"):
        _resolve_case(case, mmproj="   ")

    for duplicate in (("--mmproj", projector), (f"--mmproj={projector}",)):
        with pytest.raises(ValueError, match="cannot be set both directly and after --"):
            _resolve_case(case, mmproj=projector, extra=duplicate, extra_files=[projector])

    for short_flag in (("-mm", projector), ("-mmu", "https://example.invalid/mmproj.gguf")):
        with pytest.raises(ValueError, match="explicit typed launch options"):
            _resolve_case(case, mmproj=projector, extra=short_flag, extra_files=[projector])

    for conflict in (
        ("--mmproj-url", "https://example.invalid/mmproj.gguf"),
        ("--mmproj-url=https://example.invalid/mmproj.gguf",),
        ("--mmproj_url=https://example.invalid/mmproj.gguf",),
        ("--mmproj-auto",),
        ("--no-mmproj",),
        ("--no-mmproj-auto",),
        ("--no_mmproj_auto",),
    ):
        with pytest.raises(ValueError, match="--mmproj cannot be combined with"):
            _resolve_case(case, mmproj=projector, extra=conflict, extra_files=[projector])

    for env_pair in (
        ("LLAMA_ARG_MMPROJ", projector),
        ("LLAMA_ARG_MMPROJ_URL", "https://example.invalid/mmproj.gguf"),
        ("LLAMA_ARG_MMPROJ_AUTO", "0"),
        ("LLAMA_ARG_MMPROJ_AUTO", ""),
        ("LLAMA_ARG_NO_MMPROJ_AUTO", "1"),
        ("llama_arg_mmproj_auto", "0"),
    ):
        with pytest.raises(ValueError, match="--mmproj cannot be combined with environment"):
            _resolve_case(case, mmproj=projector, environment=(env_pair,), extra_files=[projector])

    # Offload controls remain allowed alongside typed --mmproj.
    offload, _ = _resolve_case(
        case,
        mmproj=projector,
        extra=("--no-mmproj-offload", "--image-min-tokens", "256"),
        environment=(("LLAMA_ARG_MMPROJ_OFFLOAD", "0"),),
        extra_files=[projector],
    )
    assert offload.code == 0
    assert "--mmproj" in offload.argv and "--no-mmproj-offload" in offload.argv

    # Legacy passthrough and environment controls stay untouched when typed --mmproj is unset.
    for extra, env in (
        (("--mmproj", projector), ()),
        (("--mmproj-url", "https://example.invalid/mmproj.gguf"), ()),
        (("--no-mmproj-auto",), ()),
        (
            (),
            (
                ("LLAMA_ARG_MMPROJ_AUTO", "0"),
                ("LLAMA_ARG_MMPROJ_URL", "https://example.invalid/p.gguf"),
            ),
        ),
    ):
        legacy, _ = _resolve_case(case, extra=extra, environment=env)
        assert legacy.code == 0
        if extra:
            assert list(legacy.argv)[-len(extra) :] == list(extra)


@pytest.mark.parametrize("option", ["--mmproj", "-mm"])
def test_typed_command_parses_mmproj_into_launch_spec(tmp_path, option):
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command")
    typed_command.add_command(commands)
    model = tmp_path / "model.gguf"
    projector = tmp_path / "mmproj-F16.gguf"
    args = parser.parse_args(
        [
            "launch",
            "--dry-run",
            "--model",
            str(model),
            option,
            str(projector),
            "--runtime-policy",
            str(tmp_path / "policy.json"),
        ]
    )
    spec = typed_command.specification(args)
    assert spec.mmproj == str(projector.resolve())
