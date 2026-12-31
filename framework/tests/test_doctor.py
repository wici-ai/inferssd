"""Read-only, independently actionable diagnostic checks."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from inferssd.app import doctor, service
from inferssd.cli import main
from inferssd.launch.resources import EngineResources


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    for key in ("HOME", "USERPROFILE", "LOCALAPPDATA", "XDG_STATE_HOME", "INFERSSD_HOME"):
        monkeypatch.setenv(key, str(tmp_path))
    monkeypatch.setenv("INFERSSD_RESOURCES", str(tmp_path / "uninstalled.json"))
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "no-user-secrets-in-output")
    monkeypatch.setattr(doctor, "deployment_for", lambda path: EngineResources(sys.executable))
    return tmp_path


def report(capsys, code, *args):
    assert main(["doctor", "--json", *args]) == code
    captured = capsys.readouterr()
    assert not captured.err and len(captured.out.splitlines()) == 1
    assert "no-user-secrets-in-output" not in captured.out
    obj = json.loads(captured.out)
    assert obj["schema_version"] == 1
    rows = obj["checks"]
    checks = {row["id"]: row for row in rows}
    assert len(rows) == len(checks)
    assert all(item["message"] for item in rows)
    assert all(item["hint"] for item in rows if item["status"] != "pass")
    return checks


def test_clean_install_and_explicit_service_requirement(isolated, capsys):
    checks = report(capsys, 0)
    assert {key: item["status"] for key, item in checks.items()} == {
        "engine": "pass",
        "profile": "warn",
        "models": "warn",
        "service": "warn",
    }
    missing = report(capsys, 1, "--port", "18080")
    assert missing["service"]["status"] == "fail"
    assert not list(isolated.iterdir())


def test_invalid_port_is_usage_error(isolated, capsys):
    with pytest.raises(SystemExit) as error:
        main(["doctor", "--json", "--port", "65536"])
    assert error.value.code == 2 and not capsys.readouterr().out
    assert not list(isolated.iterdir())


@pytest.mark.parametrize("error", [OSError(), ValueError(), RuntimeError()])
def test_engine_failure_still_reports_other_checks(isolated, monkeypatch, capsys, error):
    monkeypatch.setattr(doctor, "deployment_for", Mock(side_effect=error))
    checks = report(capsys, 1)
    assert checks["engine"]["status"] == "fail" and checks["models"]["status"] == "warn"
    assert "profile" in checks and "service" in checks
    assert not list(isolated.iterdir())


@pytest.mark.skipif(sys.platform != "win32", reason="Windows executable identification")
@pytest.mark.parametrize("payload", [b"ordinary text", b"MZ"])
def test_windows_invalid_executable_still_reports_all_checks(
    isolated, monkeypatch, capsys, payload
):
    from inferssd.app.command import deployment_for

    server = isolated / "server.exe"
    server.write_bytes(payload)
    descriptor = isolated / "engine.json"
    descriptor.write_text(
        json.dumps(
            {
                "schema": "inferssd-engine 1",
                "binary": server.name,
                "capabilities": {"settings": "inferssd-settings 1", "telemetry": 1},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(doctor, "deployment_for", deployment_for)
    assert Path(deployment_for(descriptor).binary) == server
    checks = report(capsys, 1, "--resources", str(descriptor))
    assert checks["engine"]["status"] == "fail"
    assert set(checks) == {"engine", "models", "profile", "service"}


@pytest.mark.parametrize("malformed", [[{}], [["CUDA"]]])
def test_malformed_backend_still_returns_complete_report(isolated, monkeypatch, capsys, malformed):
    from inferssd.app.command import deployment_for

    monkeypatch.setattr(doctor, "deployment_for", deployment_for)
    descriptor = isolated / "engine.json"
    descriptor.write_text(
        json.dumps(
            {
                "schema": "inferssd-engine 1",
                "binary": sys.executable,
                "capabilities": {
                    "settings": "inferssd-settings 1",
                    "telemetry": 1,
                    "gpu_backends": malformed,
                },
            }
        ),
        encoding="utf-8",
    )
    checks = report(capsys, 1, "--resources", str(descriptor))
    assert set(checks) == {"engine", "models", "profile", "service"}
    assert checks["engine"]["status"] == "fail"
    assert main(["models", "--json", "--resources", str(descriptor)]) == 1
    assert not capsys.readouterr().out


def test_stale_profile_and_broken_catalog(isolated, monkeypatch, capsys):
    monkeypatch.setattr(doctor.store, "load_current", lambda: {})
    monkeypatch.setattr(doctor, "live_identity", lambda host: {})
    monkeypatch.setattr(
        doctor.store,
        "plan_refresh",
        lambda *args: SimpleNamespace(sections=(("memory", "changed"),), stale_storage=False),
    )
    monkeypatch.setattr(doctor, "list_models", Mock(side_effect=RuntimeError("unavailable")))
    checks = report(capsys, 1)
    assert checks["profile"]["status"] == "warn"
    assert checks["models"]["status"] == "fail"
    assert not list(isolated.iterdir())


@pytest.mark.parametrize("agent", ["codex", "claude"])
def test_agent_and_service_checked_independently(isolated, monkeypatch, capsys, agent):
    monkeypatch.setattr(doctor, "resolve_client", Mock(side_effect=RuntimeError("missing")))
    checks = report(capsys, 1, "--agent", agent)
    assert checks["agent"]["status"] == checks["service"]["status"] == "fail"
    hint = "start codex" if agent == "codex" else "inferssd serve"
    assert hint in checks["service"]["hint"]
    monkeypatch.setattr(doctor, "resolve_client", lambda name: SimpleNamespace(version=None))
    ref = service.ServiceRef(
        "a" * 32, 42, "127.0.0.1", 18181, Path("demo.gguf"), "Demo", 8192, True
    )
    monkeypatch.setattr(service, "discover", lambda: [ref])
    ready = report(capsys, 0, "--agent", agent)
    assert ready["agent"]["status"] == "warn"
    assert ready["service"]["status"] == "pass"
    assert "sleeping" in ready["service"]["message"]
    assert main(["doctor", "--agent", agent]) == 0
    assert "[pass] service: Demo on 127.0.0.1:18181" in capsys.readouterr().out
    assert not list(isolated.iterdir())
