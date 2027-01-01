"""Publish standalone servers and borrow a verified loopback connection without owning it."""

from __future__ import annotations

import json
import os
import re
import socket
import stat
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from http.client import HTTPConnection, HTTPException, HTTPResponse
from pathlib import Path
from subprocess import SubprocessError
from typing import Any, Optional

from inferssd.app.chat import thinking_options
from inferssd.configuration.settings import host_platform
from inferssd.launch.resources import data_directory
from inferssd.launch.typed import LOOPBACK
from inferssd.platform.host import Resources
from inferssd.platform.policy import Policy
from inferssd.platform.worker import save

PROBE_SECONDS = 3.0
RUN_ID = re.compile(r"[0-9a-f]{32}")
INDEX = re.compile(r"serve-([1-9][0-9]{0,4})\.json")
# The worker can still have a null returncode while cleanup retains the device lock.
STOPPING = (
    "STOP",
    "controller-exit.jsonl",
    "ownership.json",
    "guardian-quarantine.json",
    "worker-quarantine.json",
    "scope-cleanup.json",
    "guardian-cleanup.json",
    "resources-after.json",
)


class ServiceError(RuntimeError):
    """The session has lost its verified target. Do not send or retry a prompt."""


@dataclass(frozen=True)
class ServiceRef:
    run_id: str
    pid: int
    host: str
    port: int
    model_path: Path
    model_id: str
    n_ctx: Optional[int]
    is_sleeping: bool
    owned: bool = False
    _directory_id: Optional[tuple[int, int]] = field(default=None, repr=False)


def _state() -> Path:
    return data_directory().resolve() / "state"


def _index(run_id: str, port: int) -> dict[str, Any]:
    if not RUN_ID.fullmatch(run_id) or type(port) is not int or not 1 <= port <= 65535:
        raise ServiceError("Invalid server run ID or port.")
    return {"schema_version": 1, "run_id": run_id, "host": LOOPBACK, "port": port}


def publish_ready(run_dir: Path, port: int) -> None:
    """Best-effort hint published after the controller confirms its listener."""
    try:
        state = _state()
        if run_dir != state / "runs" / run_dir.name:
            raise ServiceError("Unexpected run directory.")
        # The device lease serializes publishers. save replaces a complete sibling file.
        save(state / f"serve-{port}.json", _index(run_dir.name, port))
    except (OSError, ValueError, RuntimeError):
        print("Warning: server is running but discovery could not be published.", file=sys.stderr)


def _info(path: Path, *, directory: bool = False) -> os.stat_result:
    info = path.lstat()
    matches = stat.S_ISDIR if directory else stat.S_ISREG
    if not matches(info.st_mode) or (
        sys.platform == "win32" and info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise ServiceError("Unexpected link or file type in server records.")
    return info


def _record(path: Path) -> dict[str, Any]:
    _info(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ServiceError("Malformed server record.")
    return value


def _published(state: Path, port: int) -> str:
    try:
        index = _record(state / f"serve-{port}.json")
    except FileNotFoundError:
        raise ServiceError(
            f"No published server on port {port}. Start or restart it with this version of "
            "'inferssd serve'."
        ) from None
    run_id = index.get("run_id")
    if (
        not isinstance(run_id, str)
        or type(index.get("schema_version")) is not int
        or type(index.get("port")) is not int
        or index != _index(run_id, port)
    ):
        raise ServiceError("Invalid server discovery record.")
    return run_id


def _launch_model(argv: object, port: int) -> Path:
    # Match the final native server command, not the CLI's source argument or a draft model.
    if not isinstance(argv, list) or not all(isinstance(x, str) for x in argv):
        raise ServiceError("Invalid server launch arguments.")
    for name, value in (("--host", LOOPBACK), ("--port", str(port))):
        if argv.count(name) != 1 or argv[-1] == name or argv[argv.index(name) + 1] != value:
            raise ServiceError("Server listener differs from the published address.")
    if len(argv) < 3 or argv[1] != "-m" or argv.count("-m") != 1:
        raise ServiceError("Missing server model.")
    path = Path(argv[2])
    if not path.is_absolute() or ".." in path.parts or "\x00" in argv[2]:
        raise ServiceError("Invalid server model path.")
    return path


def _running(port: int, private: Optional[Path] = None) -> ServiceRef:
    """Locate the server process, never the launcher, controller or guardian."""
    state = _state()
    if type(port) is not int or not 1 <= port <= 65535:
        raise ServiceError("Invalid server port.")
    try:
        _info(state, directory=True)
        run_id = _published(state, port) if private is None else private.name
        run_dir = state / "runs" / run_id
        if not RUN_ID.fullmatch(run_id) or (private is not None and private != run_dir):
            raise ServiceError("Invalid server run directory.")
        _info(run_dir.parent, directory=True)
        info = _info(run_dir, directory=True)
        runtime = _record(run_dir / "runtime.json")
        status = _record(run_dir / "server-state.json")
        if (
            runtime.get("directory") != str(run_dir)
            or runtime.get("command_mode") is not False
            or not isinstance(runtime.get("policy"), dict)
        ):
            raise ServiceError("Invalid server runtime record.")
        policy = Policy.read(runtime["policy"])
        if (
            policy.platform != host_platform()
            or Path(policy.lock_path) != state / "runtime.lock"
            or Path(policy.stop_path) != state / "runtime.stop"
        ):
            raise ServiceError("Server policy differs from this installation.")
        pid = status.get("pid")
        if (
            type(pid) is not int
            or pid <= 0
            or status.get("returncode", 1) is not None
            or (state / "runtime.stop").exists()
            or any((run_dir / marker).exists() for marker in STOPPING)
        ):
            raise ServiceError("The selected server has stopped or is shutting down.")
        model = _launch_model(runtime.get("argv"), port)
        Resources(policy).confirm_listener(pid, LOOPBACK, port)
        if not os.path.samestat(info, _info(run_dir, directory=True)):
            raise ServiceError("Server run directory changed.")
        return ServiceRef(
            run_id,
            pid,
            LOOPBACK,
            port,
            model,
            "",
            None,
            False,
            private is not None,
            (info.st_dev, info.st_ino),
        )
    except ServiceError:
        raise
    except FileNotFoundError:
        raise ServiceError(
            f"No live server records for port {port}. Start or restart with 'inferssd serve'."
        ) from None
    except (OSError, ValueError, RuntimeError, OverflowError, TypeError, SubprocessError):
        raise ServiceError(f"Could not verify server records or listener on port {port}.") from None


def check_process(ref: ServiceRef) -> None:
    """Recheck the same process without sending an HTTP request."""
    private = _state() / "runs" / ref.run_id if ref.owned else None
    current = _running(ref.port, private)
    if current != replace(ref, model_id="", n_ctx=None, is_sleeping=False):
        raise ServiceError("The selected server changed. Reconnect explicitly.")


def _remaining(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise ServiceError("Server probe timed out.")
    return remaining


class _ProbeSocket(socket.socket):
    """Apply one deadline to all reads, even partial HTTP headers and chunked bodies."""

    deadline: Optional[float] = None

    def recv_into(self, buffer: Any, nbytes: int = 0, flags: int = 0) -> int:
        # HTTPResponse reads through socket.makefile(). A fixed socket timeout alone
        # would allow a peer to extend discovery indefinitely by sending a byte at a time.
        if self.deadline is not None:
            self.settimeout(_remaining(self.deadline))
        return super().recv_into(buffer, nbytes, flags)


def _get(connection: HTTPConnection, path: str, deadline: float) -> dict[str, Any]:
    sock = connection.sock
    if sock is None:
        raise ServiceError("The server connection closed.")
    sock.settimeout(_remaining(deadline))
    connection.request("GET", path)
    with connection.getresponse() as response:
        if response.status != 200:
            raise ServiceError(f"Server probe {path} returned HTTP {response.status}.")
        value = json.load(response)
        if not isinstance(value, dict):
            raise ServiceError(f"Invalid response to {path}.")
        return value


@contextmanager
def _probe(ref: ServiceRef) -> Iterator[tuple[ServiceRef, HTTPConnection, object]]:
    deadline = time.monotonic() + PROBE_SECONDS
    # No proxy, redirect or automatic reopening of a verified connection.
    connection = HTTPConnection(LOOPBACK, ref.port, timeout=_remaining(deadline))
    connection.auto_open = 0
    try:
        try:
            sock = _ProbeSocket(socket.AF_INET, socket.SOCK_STREAM)
            connection.sock = sock
            sock.deadline = deadline
            sock.settimeout(_remaining(deadline))
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.connect((LOOPBACK, ref.port))
            if _get(connection, "/health", deadline).get("status") != "ok":
                raise ServiceError("Server is not ready.")
            props = _get(connection, "/props", deadline)
            models = _get(connection, "/v1/models", deadline).get("data")
            alias = props.get("model_alias")
            path = props.get("model_path")
            if (
                not isinstance(path, str)
                or Path(path) != ref.model_path
                or not isinstance(alias, str)
                or not alias.strip()
                or not alias.isprintable()
                or (ref.model_id and alias != ref.model_id)
                or not isinstance(models, list)
                or len(models) != 1
                or not isinstance(models[0], dict)
                or models[0].get("id") != alias
            ):
                raise ServiceError("The server model does not match the selected model.")
            settings = props.get("default_generation_settings")
            context = settings.get("n_ctx") if isinstance(settings, dict) else None
            sleeping = props.get("is_sleeping")
            if not isinstance(sleeping, bool):
                raise ServiceError("Missing server sleep state.")
            current = replace(
                ref,
                model_id=alias,
                is_sleeping=sleeping,
                n_ctx=context if type(context) is int and context > 0 else None,
            )
            check_process(current)
            _remaining(deadline)
            sock.deadline = None
        except (OSError, HTTPException, ValueError, RecursionError):
            raise ServiceError(f"Could not verify server on port {ref.port}.") from None
        yield current, connection, props.get("reasoning")
    finally:
        connection.close()


def _verified(candidate: ServiceRef) -> ServiceRef:
    with _probe(candidate) as (current, _, _):
        return current


def attach(port: int) -> ServiceRef:
    return _verified(_running(port))


def owned(run_dir: Path, port: int) -> ServiceRef:
    """For a private session only, a server which has never been published."""
    return _verified(_running(port, run_dir))


def verify(ref: ServiceRef) -> ServiceRef:
    check_process(ref)
    return _verified(ref)


def discover(port: Optional[int] = None) -> list[ServiceRef]:
    """Ignore unavailable or stale entries. Explicit attachment reports the reason."""
    if port is None:
        try:
            state = _state()
            _info(state, directory=True)
            ports = sorted(
                int(match[1]) for path in state.iterdir() if (match := INDEX.fullmatch(path.name))
            )
        except (OSError, ServiceError):
            return []
    else:
        ports = [port]
    result = []
    for candidate in ports:
        try:
            result.append(attach(candidate))
        except ServiceError:
            continue
    return result


@contextmanager
def post(ref: ServiceRef, payload: dict[str, Any]) -> Iterator[HTTPResponse]:
    """Send once on the socket on which this turn verified the service."""
    check_process(ref)
    with _probe(ref) as (_, connection, reasoning):
        if connection.sock is None:
            raise ServiceError("The server closed the verified connection. Reconnect explicitly.")
        connection.sock.settimeout(7200)  # same generation timeout as the original terminal client
        data = json.dumps({**payload, **thinking_options(reasoning)}).encode()
        connection.request(
            "POST", "/v1/chat/completions", data, {"Content-Type": "application/json"}
        )
        with connection.getresponse() as response:
            if response.status in (429, 503):
                raise RuntimeError("The server is busy. Try again later.")
            if response.status != 200:
                raise RuntimeError(f"Chat request failed with HTTP {response.status}.")
            yield response
