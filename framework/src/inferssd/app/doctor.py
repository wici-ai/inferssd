"""Read-only installation and local service checks for people and scripts."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from subprocess import SubprocessError
from typing import Optional

from inferssd.app import service
from inferssd.app.agents import resolve_client
from inferssd.app.command import deployment_for
from inferssd.app.local_models import list_models
from inferssd.launch.resources import data_directory
from inferssd.machine import store
from inferssd.machine.identity import GPUQueryFailed, NativeHost, live_identity
from inferssd.platform.windows import win32

CHECK_ERRORS = (ValueError, OSError, RuntimeError, SubprocessError)


def _check(key: str, status: str, message: str, hint: str = "") -> dict[str, str]:
    result = {"id": key, "status": status, "message": message}
    if hint:
        result["hint"] = hint
    return result


def _profile() -> dict[str, str]:
    try:
        saved = store.load_current()
        if saved is None:
            return _check(
                "profile", "warn", "No machine profile.", "First launch measures this machine."
            )
        refresh = store.plan_refresh(saved, live_identity(NativeHost()), [], False)
        if not refresh.sections and not refresh.stale_storage:
            return _check("profile", "pass", "The saved hardware profile is current.")
        message = "The machine profile needs a refresh."
    except GPUQueryFailed:
        return _check(
            "profile",
            "warn",
            "Cannot verify current GPU hardware.",
            "Check the GPU driver and device availability before profiling.",
        )
    except CHECK_ERRORS:
        message = "Could not validate the saved machine profile."
    return _check("profile", "warn", message, "Run inferssd profile to refresh it.")


def _service(port: Optional[int], agent: Optional[str]) -> dict[str, str]:
    try:
        servers = [service.attach(port)] if port is not None else service.discover()
        if servers:
            ref = servers[0]
            state = "sleeping" if ref.is_sleeping else "ready"
            return _check("service", "pass", f"{ref.model_id} on {ref.host}:{ref.port} ({state}).")
        message = "No reusable local server."
    except service.ServiceError as error:
        message = str(error)
    hint = "Use inferssd chat to choose a model."
    if port is not None:
        hint = f"Check inferssd serve on port {port}."
    elif agent == "codex":
        hint = "Use inferssd start codex to choose a model and start a temporary server."
    elif agent:
        hint = "Start a model with inferssd serve first."
    return _check("service", "fail" if port is not None or agent else "warn", message, hint)


def _agent(name: str) -> dict[str, str]:
    try:
        client = resolve_client(name)
    except CHECK_ERRORS:
        return _check(
            "agent", "fail", f"No supported {name} executable.", f"Install {name} on PATH."
        )
    # Never execute a client, load account data or present a login prompt in diagnostics.
    version = f" {client.version}" if client.version else ""
    return _check(
        "agent",
        "warn",
        f"Found {name}{version}. Protocol compatibility is unverified.",
        "Check the client version and its local endpoint.",
    )


def diagnose(resources: Path, port: Optional[int], agent: Optional[str], as_json: bool) -> int:
    checks: list[dict[str, str]] = []
    try:
        engine = deployment_for(resources)
        # On Windows X_OK alone also succeeds on plain text files.
        if sys.platform == "win32" and not win32.is_windows_executable(engine.binary):
            raise ValueError("Expected a Windows executable.")
    except CHECK_ERRORS:
        engine = None
        checks.append(
            _check(
                "engine",
                "fail",
                "Missing, invalid or incompatible engine.",
                "Check --resources or rerun the InferSSD installer.",
            )
        )
    else:
        checks.append(_check("engine", "pass", "Local engine is executable."))
    checks.append(_profile())
    if engine is None:
        models = _check("models", "warn", "Model selection unavailable.", "Fix the engine first.")
    else:
        try:
            local = list_models(data_directory() / "models", engine.binary)
        except CHECK_ERRORS:
            models = _check("models", "fail", "Cannot list models.", "Check inferssd models.")
        else:
            models = (
                _check("models", "pass", f"{len(local)} local model(s).")
                if local
                else _check("models", "warn", "No local models.", "Use -m FILE or -hf OWNER/REPO.")
            )
    checks.extend([models, _service(port, agent)])
    if agent:
        checks.append(_agent(agent))
    if as_json:
        print(json.dumps({"schema_version": 1, "checks": checks}, separators=(",", ":")))
    else:
        for check in checks:
            print(f"[{check['status']}] {check['id']}: {check['message']}")
            if "hint" in check:
                print("  " + check["hint"])
    return int(any(check["status"] == "fail" for check in checks))
