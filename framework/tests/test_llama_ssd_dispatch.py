# SPDX-License-Identifier: Apache-2.0
"""Run bundled native tools, preserving their own command-line parsing."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from inferssd import cli


@pytest.fixture
def windows_package(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "host_platform", lambda: "windows")
    descriptor = tmp_path / "engine-resources.json"
    descriptor.write_text(
        json.dumps(
            {
                "schema": "inferssd-engine 1",
                "binary": "bin/inferssd-server.exe",
                "templates": {"muse": "templates/muse.jinja"},
                "capabilities": {"settings": "inferssd-settings 1", "telemetry": 1},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("INFERSSD_RESOURCES", str(descriptor))
    binaries = tmp_path / "bin"
    binaries.mkdir()
    (binaries / "inferssd-server.exe").touch()
    for name in cli.NATIVE_LLAMA_TOOLS:
        (binaries / ("llama-" + name + ".exe")).touch()
    execute = Mock(return_value=SimpleNamespace(returncode=7))
    monkeypatch.setattr(cli.subprocess, "run", execute)
    return SimpleNamespace(binaries=binaries, execute=execute)


@pytest.mark.parametrize(
    "name,binary",
    [
        ("tts", "llama-tts"),
        ("diffusion-cli", "llama-diffusion-cli"),
    ],
)
def test_native_tools_preserve_arguments(windows_package, name, binary):
    options = ["-m", "model dir/model.gguf", "-p", "--help"]
    assert cli.main(["llama", name, *options]) == 7
    windows_package.execute.assert_called_once_with(
        [str(windows_package.binaries / (binary + ".exe")), *options], check=False
    )


@pytest.mark.parametrize("alias, command", cli.MANAGED_LLAMA_COMMANDS.items())
def test_inference_aliases_use_the_managed_launch(windows_package, monkeypatch, alias, command):
    launch = Mock(return_value=7)
    monkeypatch.setattr(cli, "run_app", launch)
    options = ["-m", "model dir/model.gguf", "-c", "256", "--no-mmproj"]
    assert cli.main(["llama", alias, *options]) == 7
    managed_args = launch.call_args.args[0]
    assert cli.main([command, *options]) == 7
    assert vars(launch.call_args.args[0]) == vars(managed_args)
    windows_package.execute.assert_not_called()


def test_native_version_uses_the_same_server(windows_package):
    assert cli.main(["llama", "version"]) == 7
    windows_package.execute.assert_called_once_with(
        [str(windows_package.binaries / "inferssd-server.exe"), "--version"],
        check=False,
    )


def test_help_does_not_start_an_executable(windows_package, capsys):
    assert cli.main(["llama", "--help"]) == 0
    assert "completion" in capsys.readouterr().out
    windows_package.execute.assert_not_called()


def test_missing_native_tool_reports_an_installation_error(windows_package, capsys):
    (windows_package.binaries / "llama-tts.exe").unlink()
    with pytest.raises(SystemExit) as exc:
        cli.main(["llama", "tts", "-m", "model.gguf"])
    assert exc.value.code == 2
    assert "installed engine has no llama-tts.exe" in capsys.readouterr().err
    windows_package.execute.assert_not_called()
