"""Local discovery and terminal selection without any model weights or Hub requests."""

import io
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from inferssd.app import hub
from inferssd.app.local_models import ModelOption, list_models, print_models
from inferssd.app.picker import pick
from inferssd.cli import main

SHARDS = [f"Q4_K_M/Model-Q4_K_M-0000{i}-of-00002.gguf" for i in (1, 2)]
PROJECTOR = "mmproj-F16.gguf"
DRAFT = "draft-Model-Q4_K_M.gguf"
PARTIAL = "Broken-Q8_0-00001-of-00002.gguf"
LOOSE = "Model-Q4_K_M+LoRA.gguf"


@pytest.fixture
def root(tmp_path, monkeypatch):
    for key in ("INFERSSD_HOME", "HOME", "USERPROFILE", "LOCALAPPDATA", "XDG_STATE_HOME"):
        monkeypatch.setenv(key, str(tmp_path / "private"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    path = tmp_path / "\u672c\u5730 models"
    path.mkdir()
    return path


def write_files(folder, names):
    for name in names:
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture")


def model_files(root):
    write_files(root, [LOOSE, ".cache/staging.gguf", "partial.gguf.incomplete", "README.md"])
    for group in ("B", "A"):
        write_files(root / group, [*reversed(SHARDS), DRAFT, PARTIAL, ".cache/nested.gguf"])
    write_files(root / "A", [PROJECTOR])
    return [
        ModelOption(["A/" + name for name in SHARDS], "Q4_K_M", 14, ["A/" + PROJECTOR]),
        ModelOption(["B/" + name for name in SHARDS], "Q4_K_M", 14, []),
        ModelOption([LOOSE], "", 7, []),
    ]


def option(files, quant="", projector=()):
    return {
        "options": [{"model": files, "quant": quant, "projector": list(projector)}],
        "drafts": [],
    }


def test_discovery_uses_one_native_query_per_group(root, monkeypatch, capsys):
    expected = model_files(root)
    answer = option(SHARDS, "Q4_K_M", [PROJECTOR])
    answer["drafts"] = [{"files": [DRAFT]}]
    query = Mock(side_effect=[option([LOOSE]), answer, option(SHARDS, "Q4_K_M")])
    monkeypatch.setattr(hub, "native_options", query)
    models = list_models(root, "binary")
    assert models == expected
    assert [call.args for call in query.call_args_list] == [
        ("binary", [LOOSE]),
        ("binary", sorted([*SHARDS, PROJECTOR, DRAFT, PARTIAL])),
        ("binary", sorted([*SHARDS, DRAFT, PARTIAL])),
    ]
    print_models(models, as_json=True)
    out, err = capsys.readouterr()
    assert len(out.splitlines()) == 1 and not err
    report = json.loads(out)
    assert report["schema_version"] == 1
    assert report["models"] == [vars(item) for item in expected]
    print_models(models, as_json=False)
    out, err = capsys.readouterr()
    assert not err and len(out.splitlines()) == 3
    assert "unknown" in out and "14 B" in out and "2 shards" in out
    assert out.count("--mmproj") == 1


def test_installed_engine_excludes_incomplete_sets_and_attachments(root):
    binary = os.environ.get("INFERSSD_TEST_HUB_SERVER")
    if not binary:
        pytest.skip("set INFERSSD_TEST_HUB_SERVER to a built InferSSD server")
    expected = model_files(root)
    assert list_models(root, binary) == expected


def test_empty_or_missing_directory_never_starts_an_engine(root, monkeypatch, capsys):
    query = Mock()
    monkeypatch.setattr(hub, "native_options", query)
    missing = root / "missing"
    assert list_models(root, "binary", explicit=True) == []
    assert list_models(missing, "binary") == []
    with pytest.raises(RuntimeError, match="missing"):
        list_models(missing, "binary", explicit=True)
    assert not missing.exists()
    query.assert_not_called()
    print_models([], as_json=True)
    assert json.loads(capsys.readouterr().out) == {"schema_version": 1, "models": []}
    with pytest.raises(RuntimeError, match=r"\u672c\u5730 models.*-m .*-hf "):
        pick([], [], root)


def test_unreadable_directory_is_not_an_empty_library(root, monkeypatch):
    monkeypatch.setattr(Path, "iterdir", Mock(side_effect=PermissionError("denied")))
    with pytest.raises(RuntimeError, match="denied"):
        list_models(root, "binary")


def test_engine_response_must_use_only_names_in_this_group(root, monkeypatch):
    write_files(root, ["one/a.gguf", "two/b.gguf"])
    response = json.dumps(option(["../two/b.gguf"]))
    monkeypatch.setattr(
        hub,
        "run_captured",
        Mock(return_value=subprocess.CompletedProcess(["binary"], 0, stdout=response, stderr="")),
    )
    with pytest.raises(RuntimeError, match="invalid engine model options"):
        list_models(root, "binary")


def test_engine_timeout_is_reported(root, monkeypatch):
    write_files(root, [LOOSE])
    monkeypatch.setattr(hub, "native_options", Mock(side_effect=subprocess.TimeoutExpired("x", 1)))
    with pytest.raises(RuntimeError, match="timed out"):
        list_models(root, "binary")


def test_file_links_preserve_snapshot_names_and_directory_links_do_not_recurse(root, monkeypatch):
    blob = root.parent / "123abc"
    blob.write_bytes(b"GGUF")
    link = root / "\u6a21\u578b Q4.gguf"
    try:
        link.symlink_to(blob)
        (root / "missing.gguf").symlink_to(root / "missing")
        (root / "loop").symlink_to(root, target_is_directory=True)
    except OSError as error:
        if sys.platform == "win32" and error.winerror == 1314:
            pytest.skip("Windows symlink privilege unavailable")
        raise
    query = Mock(return_value=option([link.name]))
    monkeypatch.setattr(hub, "native_options", query)
    models = list_models(root, "binary")
    query.assert_called_once_with("binary", [link.name])
    monkeypatch.setattr(sys, "stdin", io.StringIO("\n"))
    assert pick([], models, root) == link.absolute()
    assert models[0].bytes == 4


@pytest.mark.skipif(sys.platform != "win32", reason="Windows junction")
def test_directory_junction_is_skipped(root, monkeypatch):
    import _winapi

    target = root.parent / "elsewhere"
    write_files(target, [LOOSE])
    _winapi.CreateJunction(str(target), str(root / "junction"))
    query = Mock()
    monkeypatch.setattr(hub, "native_options", query)
    assert list_models(root, "binary") == []
    query.assert_not_called()


def service(path, port=8080, sleeping=False):
    return SimpleNamespace(
        model_path=path, model_id=path.stem, port=port, n_ctx=4096, is_sleeping=sleeping
    )


def test_services_first_with_stable_port_order_and_no_duplicate_local_model(
    root, monkeypatch, capsys
):
    models = model_files(root)
    first = service(root / LOOSE, sleeping=True)
    second = service(root / "other.gguf", port=9000)
    monkeypatch.setattr(sys, "stdin", io.StringIO("0\ninvalid\n5\n\n"))
    assert pick([second, first], models, root) is first
    out, err = capsys.readouterr()
    assert not out and "\x1b" not in err
    assert err.index(":8080") < err.index(":9000") < err.index("[local]")
    assert err.count("[local]") == 2 and "wakes" in err
    assert err.count("Enter a number") == 3


@pytest.mark.parametrize("reply", ["q\n", "Q\n", ""])
def test_quit_or_eof_cancels_the_menu(root, monkeypatch, reply):
    monkeypatch.setattr(sys, "stdin", io.StringIO(reply))
    assert pick([], model_files(root), root) is None


@pytest.mark.parametrize("command", [["chat"], ["start", "codex"]])
@pytest.mark.parametrize("redirect", ["stdin", "stdout"])
def test_redirected_terminal_does_not_enter_picker(root, monkeypatch, command, redirect):
    from inferssd.app import agents, service

    def unexpected(*args):
        pytest.fail("terminal check must precede model and client discovery")

    monkeypatch.setattr(agents, "resolve_client", unexpected)
    monkeypatch.setattr(service, "discover", unexpected)
    for name in ("stdin", "stdout"):
        stream = io.StringIO()
        stream.isatty = Mock(return_value=name != redirect)
        monkeypatch.setattr(sys, name, stream)
    with pytest.raises(SystemExit) as error:
        main(command)
    assert error.value.code == 2
    assert sys.stdin.tell() == 0 and sys.stdout.getvalue() == ""


def test_unprintable_labels_cannot_control_the_terminal(root, monkeypatch, capsys):
    running = service(root / LOOSE)
    running.model_id = "Example\x1b[2J\n"
    model = ModelOption(["bad\nlabel.gguf"], "", 10 << 30, [])
    monkeypatch.setattr(sys, "stdin", io.StringIO("q\n"))
    assert pick([running], [model], root) is None
    out, err = capsys.readouterr()
    assert not out and "\x1b" not in err and len(err.splitlines()) == 3
    assert "10.0 GiB" in err


def test_selection_rechecks_every_shard(root, monkeypatch):
    models = model_files(root)
    monkeypatch.setattr(sys, "stdin", io.StringIO("\n2\n2\n"))
    assert pick([], models, root) == root / "A" / SHARDS[0]
    assert pick([], models, root) == root / "B" / SHARDS[0]
    (root / "B" / SHARDS[1]).unlink()
    with pytest.raises(RuntimeError, match="shard is no longer available"):
        pick([], models, root)


@pytest.mark.skipif(os.name != "posix", reason="POSIX pseudo-terminal")
def test_numbered_menu_on_terminal(root, monkeypatch, capsys):
    import pty

    master, slave = pty.openpty()
    with os.fdopen(master, "wb", buffering=0) as sender, os.fdopen(slave) as terminal:
        monkeypatch.setattr(sys, "stdin", terminal)
        assert terminal.isatty()
        sender.write(b"98\n\n")
        assert pick([], model_files(root), root) == root / "A" / SHARDS[0]
    out, err = capsys.readouterr()
    assert not out and "Enter a number" in err
