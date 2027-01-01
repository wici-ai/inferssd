"""The public root help lists every supported command once."""

import json
from importlib import metadata

import pytest

from inferssd.cli import main
from inferssd.launch.typed import PROFILES


@pytest.mark.parametrize(
    "args",
    [
        ["--version", "chat", "-hf", "org/repo", "-p", "hello"],
        ["--version", "models"],
        ["--version", "doctor", "--json"],
        ["--version", "start", "claude", "-m", "demo.gguf"],
        ["--json", "chat", "--attach", "-p", "hello"],
        ["--json", "start", "codex", "-hf", "org/repo"],
    ],
)
def test_conflicting_root_flags_never_run_the_command(args, monkeypatch, capsys):
    from inferssd import cli

    monkeypatch.setattr(cli, "run_app", lambda _: pytest.fail("unexpected command dispatch"))
    with pytest.raises(SystemExit) as error:
        main(args)
    text = capsys.readouterr()
    assert error.value.code == 2 and not text.out
    assert args[0] in text.err and args[1] in text.err


@pytest.mark.parametrize("command", ["models", "doctor"])
def test_json_flag_is_preserved_before_or_after_read_only_command(command, monkeypatch):
    from inferssd import cli

    monkeypatch.setattr(cli, "run_app", lambda args: int(not args.json))
    assert main(["--json", command]) == main([command, "--json"]) == 0
    assert main([command]) == 1


def test_help_lists_every_command(capsys):
    with pytest.raises(SystemExit) as error:
        main(["--help"])
    text = " ".join(capsys.readouterr().out.split())
    commands = text.split("{", 1)[1].split("}", 1)[0].replace(" ", "").split(",")
    assert error.value.code == 0
    assert commands == [
        "chat",
        "cli",
        "serve",
        "models",
        "doctor",
        "start",
        "model-options",
        "profile",
        "diffusion",
    ]
    for line in (
        "chat in the terminal",
        "start the OpenAI-compatible API",
        "list the models a folder's or repository's GGUF files hold, as JSON",
        "measure this machine",
        "direct NVMe weight prefetch utilities",
    ):
        assert line in text


def test_diffusion_help_lists_subcommands(capsys):
    with pytest.raises(SystemExit) as error:
        main(["diffusion", "--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert error.value.code == 0
    assert "isolated-read" in text
    assert "probe" in text


@pytest.mark.parametrize(
    "command",
    ["launch", "launch-recorded", "configuration", "source", "bootstrap-records", "report"]
    + ["probe", "validate", "plan", "settings", "fit"],
)
def test_removed_commands_are_refused(capsys, command):
    with pytest.raises(SystemExit) as error:
        main([command, "--help"])
    assert error.value.code == 2 and "invalid choice" in capsys.readouterr().err


def test_version_is_the_installed_packages(capsys, monkeypatch, tmp_path):
    # Without a descriptor, the release alone.
    monkeypatch.setenv("INFERSSD_RESOURCES", str(tmp_path / "missing.json"))
    assert main(["--version"]) == 0
    assert capsys.readouterr().out == f"inferssd {metadata.version('inferssd')}\n"


def test_version_names_the_build_the_installer_recorded(capsys, monkeypatch, tmp_path):
    descriptor = tmp_path / "engine-resources.json"
    revision = "03af9799129883f2ce84a490556351dd4ca70bbc"
    descriptor.write_text(
        json.dumps(
            {
                "schema": "inferssd-engine 1",
                "binary": "bin/server",
                "revision": revision,
                "version": "261106.202",
                "build": 202,
                "date": "2026-11-06",
                "branch": "main",
            }
        )
    )
    monkeypatch.setenv("INFERSSD_RESOURCES", str(descriptor))
    assert main(["--version"]) == 0
    assert capsys.readouterr().out == "inferssd 261106.202 (03af979)\n"
    assert main(["--version", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "version": "261106.202",
        "tag": None,
        "build": 202,
        "revision": revision,
        "date": "2026-11-06",
        "branch": "main",
        "label": "261106.202.03af979",
        "capabilities": {"model_profiles": list(PROFILES)},
    }


def test_version_from_a_source_archive_has_no_label(capsys, monkeypatch, tmp_path):
    descriptor = tmp_path / "engine-resources.json"
    descriptor.write_text(
        json.dumps(
            {
                "schema": "inferssd-engine 1",
                "binary": "bin/server",
                "revision": "unknown",
                "build": None,
                "date": None,
                "branch": None,
            }
        )
    )
    monkeypatch.setenv("INFERSSD_RESOURCES", str(descriptor))
    assert main(["--version", "--json"]) == 0
    value = json.loads(capsys.readouterr().out)
    assert value["label"] is None and value["revision"] is None
    assert main(["--version"]) == 0
    assert capsys.readouterr().out == f"inferssd {metadata.version('inferssd')}\n"


def test_version_rejects_other_arguments(capsys):
    with pytest.raises(SystemExit) as error:
        main(["--version", "serve"])
    assert error.value.code == 2
