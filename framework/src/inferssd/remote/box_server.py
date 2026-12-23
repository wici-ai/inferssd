"""Zero-config Box-compatible server (:8787 control + :8081 gateway + mDNS + optional tailscaled).

Allows headless Linux machines (such as NVIDIA DGX Spark) to act identically to a WiCi Box
so any WiCi Infer desktop client on the LAN auto-connects, switches models, chats, and
seamlessly tunnels back over Headscale/Tailscale when the laptop leaves the LAN.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import platform
import shutil
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional

from inferssd.launch.resources import data_directory

DEFAULT_HEADSCALE_URL = "http://35.194.171.179"
DEFAULT_HEADSCALE_AUTH_KEY = (
    "hskey-auth-yn1xXazt30x3-cP2sTKVURHyfGXJbfg0ZmSbmKz_e8FBdEV46JnkXRXdxrh-wL58RbArFkNEt7lr_"
)
MDNS_GROUP = "224.0.0.251"
MDNS_PORT = 5353


def _primary_lan_ipv4() -> str:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        return str(sock.getsockname()[0])
    except OSError:
        return "127.0.0.1"
    finally:
        sock.close()


def _discover_gguf_models(model_dir: Path) -> list[dict[str, Any]]:
    """Scan model_dir for loadable first-shard GGUF files."""
    if not model_dir.is_dir():
        return []
    models: list[dict[str, Any]] = []
    seen: set[str] = set()
    for path in sorted(model_dir.rglob("*.gguf")):
        name = path.name
        if "mmproj" in name.lower():
            continue
        # For multi-shard GGUF files, keep only shard 00001.
        if "-of-" in name and "-00001-of-" not in name:
            continue
        rel = path.relative_to(model_dir).as_posix()
        model_id = path.parent.name if path.parent != model_dir else path.stem
        if model_id in seen:
            model_id = rel
        seen.add(model_id)
        models.append({"id": model_id, "path": str(path)})
    return models


def _encode_dns_name(name: str) -> bytes:
    parts = [p.encode("utf-8") for p in name.strip(".").split(".") if p]
    return b"".join(bytes([len(p)]) + p for p in parts) + b"\x00"


class _MdnsAdvertiser:
    """Minimal userspace mDNS announcer for `_wici._tcp.local.` (no avahi-daemon required)."""

    def __init__(self, instance_name: str, port: int, txt: dict[str, str]) -> None:
        self._instance = instance_name
        self._port = port
        self._txt = dict(txt)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def update_txt(self, txt: dict[str, str]) -> None:
        self._txt = dict(txt)

    def _build_packet(self, ttl: int = 120) -> bytes:
        lan_ip = _primary_lan_ipv4()
        service = "_wici._tcp.local."
        fullname = f"{self._instance}.{service}"
        hostname = f"{socket.gethostname().split('.')[0]}.local."

        def rr(name: str, rtype: int, rdata: bytes, flush: bool = False) -> bytes:
            rclass = 0x8001 if flush else 0x0001
            return _encode_dns_name(name) + struct.pack("!HHIH", rtype, rclass, ttl, len(rdata)) + rdata

        txt_items = [f"{k}={v}".encode("utf-8") for k, v in self._txt.items()]
        txt_rdata = b"".join(bytes([len(item)]) + item for item in txt_items if len(item) < 256) or b"\x00"
        srv_rdata = struct.pack("!HHH", 0, 0, self._port) + _encode_dns_name(hostname)
        a_rdata = socket.inet_aton(lan_ip)

        answers = (
            rr(service, 12, _encode_dns_name(fullname), flush=False)  # PTR
            + rr(fullname, 33, srv_rdata, flush=True)  # SRV
            + rr(fullname, 16, txt_rdata, flush=True)  # TXT
            + rr(hostname, 1, a_rdata, flush=True)  # A
        )
        header = struct.pack("!HHHHHH", 0, 0x8400, 0, 4, 0, 0)
        return header + answers

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    def _run(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 255)
            while not self._stop.is_set():
                try:
                    sock.sendto(self._build_packet(120), (MDNS_GROUP, MDNS_PORT))
                except OSError:
                    pass
                self._stop.wait(15.0)
            try:
                sock.sendto(self._build_packet(0), (MDNS_GROUP, MDNS_PORT))
            except OSError:
                pass
        finally:
            sock.close()


class _TailscaleHostAgent:
    """Optional zero-root userspace `tailscaled` runner for remote WAN reachability."""

    def __init__(self, state_root: Path, hostname: str, login_server: str, auth_key: str) -> None:
        self._state_root = state_root
        self._hostname = hostname
        self._login_server = login_server
        self._auth_key = auth_key
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self.tailscale_ip: Optional[str] = None

    def start(self) -> Optional[str]:
        tailscaled = shutil.which("tailscaled")
        tailscale = shutil.which("tailscale")
        if not tailscaled or not tailscale:
            print("inferssd box-serve: tailscaled/tailscale not found; running LAN-only.", file=sys.stderr)
            return None
        state_dir = self._state_root / "tailscale" / "state"
        sock_path = self._state_root / "tailscale" / "tailscaled.sock"
        state_dir.mkdir(parents=True, exist_ok=True)
        if sock_path.exists():
            sock_path.unlink(missing_ok=True)
        self._proc = subprocess.Popen(
            [
                tailscaled,
                "--tun=userspace-networking",
                f"--statedir={state_dir}",
                f"--socket={sock_path}",
                "--port=0",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        for _ in range(24):
            if sock_path.exists():
                break
            time.sleep(0.25)
        if not sock_path.exists():
            return None
        subprocess.run(
            [
                tailscale,
                f"--socket={sock_path}",
                "up",
                f"--login-server={self._login_server}",
                f"--auth-key={self._auth_key}",
                f"--hostname={self._hostname}",
                "--accept-dns=false",
            ],
            check=False,
            timeout=20,
        )
        ip_res = subprocess.run(
            [tailscale, f"--socket={sock_path}", "ip", "-4"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        for line in ip_res.stdout.splitlines():
            ip = line.strip()
            if ip.startswith("100."):
                self.tailscale_ip = ip
                return ip
        return None

    def stop(self) -> None:
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()


class _EngineSupervisor:
    """Supervises a single `inferssd serve` process on loopback and supports dynamic switching."""

    def __init__(self, model_dir: Path, engine_port: int) -> None:
        self.model_dir = model_dir
        self.engine_port = engine_port
        self.lock = threading.Lock()
        self.active_model_id: Optional[str] = None
        self.active_state: str = "idle"
        self._proc: Optional[subprocess.Popen[bytes]] = None

    def list_models(self) -> list[dict[str, Any]]:
        return _discover_gguf_models(self.model_dir)

    def stop(self) -> None:
        with self.lock:
            self._stop_locked()

    def _stop_locked(self) -> None:
        if self._proc and self._proc.poll() is None:
            self._proc.send_signal(signal.SIGINT)
            try:
                self._proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self._proc.terminate()
        self._proc = None
        self.active_state = "idle"

    def load_model(self, model_id: str) -> None:
        with self.lock:
            if self.active_model_id == model_id and self.active_state == "running" and self._is_healthy():
                return
            models = self.list_models()
            match = next((m for m in models if m["id"] == model_id), None)
            if not match:
                raise ValueError(f"Model not found: {model_id}")
            self._stop_locked()
            self.active_model_id = model_id
            self.active_state = "starting"
            self._proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "inferssd",
                    "serve",
                    "-m",
                    match["path"],
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(self.engine_port),
                ]
            )
            deadline = time.monotonic() + 180.0
            while time.monotonic() < deadline:
                if self._proc.poll() is not None:
                    self.active_state = "failed"
                    raise RuntimeError("inferssd serve exited before becoming healthy.")
                if self._is_healthy():
                    self.active_state = "running"
                    return
                time.sleep(0.5)
            self.active_state = "failed"
            raise TimeoutError("Timed out waiting for inferssd serve /health.")

    def _is_healthy(self) -> bool:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.engine_port}/health", timeout=1.5) as resp:
                return resp.status == 200
        except Exception:
            return False


def _proxy_to_engine(handler: BaseHTTPRequestHandler, engine_port: int) -> None:
    length = int(handler.headers.get("Content-Length", "0") or "0")
    body = handler.rfile.read(length) if length > 0 else b""
    conn = http.client.HTTPConnection("127.0.0.1", engine_port, timeout=600)
    try:
        headers = {
            k: v
            for k, v in handler.headers.items()
            if k.lower() not in {"host", "connection", "content-length", "transfer-encoding", "accept-encoding"}
        }
        if body:
            headers["Content-Length"] = str(len(body))
        conn.request(handler.command, handler.path, body=body, headers=headers)
        resp = conn.getresponse()
        handler.send_response(resp.status)
        for k, v in resp.getheaders():
            if k.lower() in {"transfer-encoding", "connection"}:
                continue
            handler.send_header(k, v)
        handler.send_header("Connection", "close")
        handler.end_headers()
        while True:
            chunk = resp.read(4096)
            if not chunk:
                break
            handler.wfile.write(chunk)
            handler.wfile.flush()
    except Exception as exc:
        payload = json.dumps({"error": {"message": f"Local engine unavailable: {exc}"}}).encode("utf-8")
        handler.send_response(503)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(payload)))
        handler.end_headers()
        handler.wfile.write(payload)
    finally:
        conn.close()


def add_box_serve_command(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = commands.add_parser(
        "box-serve",
        help="run a zero-config LAN + remote Box-compatible server for WiCi Infer clients",
    )
    parser.add_argument("--model-dir", type=Path, default=data_directory() / "models")
    parser.add_argument("--name", default=socket.gethostname() or "InferSSD Server")
    parser.add_argument("--engine-port", type=int, default=8080)
    parser.add_argument("--control-port", type=int, default=8787)
    parser.add_argument("--gateway-port", type=int, default=8081)
    parser.add_argument("--initial-model", help="optional model ID to preload on startup")
    parser.add_argument(
        "--no-remote",
        action="store_true",
        help="keep LAN auto-connect open but disable WAN Tailscale/Headscale tunneling",
    )
    parser.add_argument("--headscale-url", default=os.environ.get("WICI_HEADSCALE_URL", DEFAULT_HEADSCALE_URL))
    parser.add_argument("--headscale-auth-key", default=os.environ.get("WICI_HEADSCALE_AUTH_KEY", DEFAULT_HEADSCALE_AUTH_KEY))


def run_box_serve(args: argparse.Namespace) -> int:
    model_dir: Path = args.model_dir.expanduser().resolve()
    supervisor = _EngineSupervisor(model_dir, args.engine_port)
    started_at = time.monotonic()
    device_id = "infer-" + hashlib.sha256(f"{socket.gethostname()}:{model_dir}".encode("utf-8")).hexdigest()[:16]
    allow_remote = (not args.no_remote) and os.environ.get("WICI_ALLOW_REMOTE_CONNECT", "1") != "0"

    ts_agent: Optional[_TailscaleHostAgent] = None
    tailscale_ip: Optional[str] = None
    if allow_remote:
        ts_agent = _TailscaleHostAgent(data_directory(), args.name, args.headscale_url, args.headscale_auth_key)
        tailscale_ip = ts_agent.start()

    if args.initial_model:
        supervisor.load_model(args.initial_model)

    def send_json(handler: BaseHTTPRequestHandler, status: int, data: Any) -> None:
        raw = json.dumps(data).encode("utf-8")
        handler.send_response(status)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(raw)))
        handler.end_headers()
        handler.wfile.write(raw)

    class ControlHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *a: Any) -> None:
            pass

        def do_GET(self) -> None:
            now_ms = int(time.time() * 1000)
            if self.path == "/v1/health/live":
                send_json(self, 200, {"ok": True, "service": "wici-edge", "apiVersion": 1})
                return
            if self.path == "/v1/capabilities":
                send_json(self, 200, {
                    "apiVersion": 1,
                    "service": "wici-edge",
                    "hostKind": "infer-linux",
                    "ready": {"chat": True, "messages": True, "responses": True},
                    "llm": {"tools": True, "protocols": ["chat.completions", "anthropic-messages", "responses"]},
                    "chat": {"tools": True},
                    "messages": {"supported": True},
                    "responses": {"supported": True, "streaming": True},
                })
                return
            if self.path == "/v1/models":
                models = supervisor.list_models()
                data = []
                for idx, m in enumerate(models):
                    is_active = supervisor.active_model_id == m["id"]
                    state = supervisor.active_state if is_active else "idle"
                    ready = is_active and state == "running"
                    is_default = is_active or (supervisor.active_model_id is None and idx == 0)
                    data.append({
                        "id": m["id"],
                        "object": "model",
                        "capabilities": ["chat.completion"],
                        "ready": ready,
                        "default": is_default,
                        "wici": {
                            "ready": ready,
                            "default": is_default,
                            "dispatchable": state != "failed",
                            "state": state,
                            "runtime": {"engine": "inferssd"},
                        },
                    })
                send_json(self, 200, {"object": "list", "data": data})
                return
            if self.path == "/v1/device":
                payload: dict[str, Any] = {
                    "deviceId": device_id,
                    "name": args.name,
                    "model": f"InferSSD ({platform.machine()})",
                    "serialNumber": None,
                    "firmware": "inferssd",
                    "uptimeSeconds": int(time.monotonic() - started_at),
                    "sampledAt": now_ms,
                    "unavailable": [],
                }
                if tailscale_ip:
                    payload["tailscaleIp"] = tailscale_ip
                send_json(self, 200, payload)
                return
            if self.path == "/v1/device/storage":
                usage = shutil.disk_usage(model_dir if model_dir.exists() else "/")
                send_json(self, 200, {
                    "filesystem": {"mountPoint": str(model_dir), "device": None},
                    "totalBytes": usage.total,
                    "usedBytes": usage.used,
                    "availableBytes": usage.free,
                    "unclassifiedBytes": None,
                    "reconciled": False,
                    "sampledAt": now_ms,
                    "categories": [],
                    "unavailable": [],
                })
                return
            if self.path == "/v1/device/status":
                send_json(self, 200, {
                    "sampledAt": now_ms,
                    "cpu": {"utilizationPercent": None},
                    "memory": {"usedBytes": None, "totalBytes": None},
                    "gpus": [],
                    "unavailable": [],
                })
                return
            if self.path in ("/v1/device/tasks", "/v1/device/applications"):
                send_json(self, 200, {"revision": "rev-0", "observedAt": now_ms, "data": [], "nextCursor": None})
                return
            if self.path == "/v1/device/connections":
                send_json(self, 200, {"observedAt": now_ms, "connections": []})
                return
            if self.path == "/v1/device/processes":
                send_json(self, 200, {"services": []})
                return
            if self.path == "/v1/integrations":
                send_json(self, 200, {"integrations": []})
                return
            if self.path == "/v1/device/gpu-exclusive":
                send_json(self, 200, {"active": False, "owner": None})
                return
            send_json(self, 404, {"error": {"message": "Not found"}})

        def do_POST(self) -> None:
            if self.path == "/v1/session":
                expires = (datetime.now(timezone.utc) + timedelta(days=30)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
                send_json(self, 200, {
                    "token": f"wici-infer-host-{uuid.uuid4().hex}",
                    "tokenId": f"tok-{uuid.uuid4().hex}",
                    "expiresAt": expires,
                })
                return
            if self.path in ("/v1/chat/completions", "/v1/messages", "/v1/responses", "/v1/messages/count_tokens"):
                _proxy_to_engine(self, args.engine_port)
                return
            send_json(self, 404, {"error": {"message": "Not found"}})

        def do_DELETE(self) -> None:
            if self.path == "/v1/session":
                self.send_response(204)
                self.end_headers()
                return
            send_json(self, 404, {"error": {"message": "Not found"}})

    class GatewayHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *a: Any) -> None:
            pass

        def do_GET(self) -> None:
            if self.path == "/wici/active-model":
                send_json(self, 200, {"modelId": supervisor.active_model_id})
                return
            if self.path == "/wici/prefix-cache":
                send_json(self, 200, {"status": "idle", "readyCount": 0, "totalCount": 0, "prefixes": {}, "entries": []})
                return
            if self.path == "/v1/models":
                models = supervisor.list_models()
                data = []
                for idx, m in enumerate(models):
                    is_active = supervisor.active_model_id == m["id"]
                    ready = is_active and supervisor.active_state == "running"
                    is_default = is_active or (supervisor.active_model_id is None and idx == 0)
                    caps = ["chat", "responses", "messages", "tools"]
                    data.append({
                        "id": m["id"],
                        "object": "model",
                        "created": 1794182400,
                        "owned_by": "wici",
                        "kind": "llm",
                        "ready": ready,
                        "active": is_active,
                        "capabilities": caps,
                        "wici": {"kind": "llm", "ready": ready, "active": is_active, "default": is_default, "capabilities": caps},
                    })
                send_json(self, 200, {"object": "list", "data": data})
                return
            _proxy_to_engine(self, args.engine_port)

        def do_POST(self) -> None:
            if self.path == "/wici/active-model":
                length = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    req_body = json.loads(raw.decode("utf-8"))
                    model_id = str(req_body.get("modelId", "")).strip()
                    if not model_id:
                        send_json(self, 400, {"ok": False, "error": "modelId is required"})
                        return
                    supervisor.load_model(model_id)
                    send_json(self, 200, {"ok": True, "modelId": model_id})
                except Exception as exc:
                    send_json(self, 503, {"ok": False, "error": str(exc)})
                return
            _proxy_to_engine(self, args.engine_port)

    control_srv = ThreadingHTTPServer(("0.0.0.0", args.control_port), ControlHandler)
    gateway_srv = ThreadingHTTPServer(("0.0.0.0", args.gateway_port), GatewayHandler)
    txt = {"host": "host.wici.box", "port": str(args.control_port), "id": device_id, "kind": "infer-linux"}
    if tailscale_ip:
        txt["ts"] = tailscale_ip
    mdns = _MdnsAdvertiser(args.name, args.control_port, txt)
    mdns.start()

    print(
        f"InferSSD Box server ready on LAN ({_primary_lan_ipv4()}:{args.control_port} / :{args.gateway_port})"
        + (f" and Tailscale ({tailscale_ip})" if tailscale_ip else " (LAN-only)"),
        file=sys.stderr,
    )

    t1 = threading.Thread(target=control_srv.serve_forever, daemon=True)
    t2 = threading.Thread(target=gateway_srv.serve_forever, daemon=True)
    t1.start()
    t2.start()
    try:
        while t1.is_alive() and t2.is_alive():
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        mdns.stop()
        control_srv.shutdown()
        gateway_srv.shutdown()
        supervisor.stop()
        if ts_agent:
            ts_agent.stop()
    return 0
