"""Exercise an installed InferSSD package with a real GGUF and a dedicated state directory.

Run on an idle test host. Uses only the Python standard library, the installed
CLI and a local model. JSON goes to stdout. Keep diagnostics on the test host.
"""

import argparse
import gzip
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# The native loader reports buffer type names, e.g. MTL0_Mapped on Apple silicon.
DEVICE = {
    "Metal": r"MTL\d+(?:_Mapped|_Private)?",
    "CUDA": r"CUDA\d+(?:_Split)?",
    "ROCm": r"ROCm\d+(?:_Split)?",
    "Vulkan": r"Vulkan\d+",
}


class Failure(Exception):
    """A failed check whose message is safe to put in the JSON report."""


def require(condition, message):
    if not condition:
        raise Failure(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def gpu_evidence(run, backend):
    """Require actual offload and a device model buffer on the requested backend."""
    layers = re.compile(r"\bload_tensors:\s+offloaded (\d+)/(\d+) layers to GPU\b")
    buffer = re.compile(
        rf"\bload_tensors:\s+({DEVICE[backend]})\s+model buffer size\s*=\s*(\d+(?:\.\d+)?) MiB\b"
    )
    count = 0
    buffers = {}
    path = run / "server.log.gz"
    stream = (
        gzip.open(path, "rt", encoding="utf-8", errors="replace")
        if path.is_file()
        else (run / "server.log").open(encoding="utf-8", errors="replace")
    )
    with stream:
        for line in stream:
            # A dry run or a reload can precede the final placement.
            if "load_tensors: loading model tensors" in line:
                count = 0
                buffers.clear()
            match = layers.search(line)
            if match:
                n, total = map(int, match.groups())
                count = n if 0 < n <= total else 0
                buffers.clear()
            match = buffer.search(line)
            if match and float(match[2]) > 0:
                buffers[match[1]] = float(match[2])
    require(count, "No positive GPU layer offload in the server log")
    require(buffers, f"No positive {backend} model buffer in the server log")
    return {"offloaded_layers": count, "model_buffers_mib": buffers}


def isolated(root, resources):
    # Keep systemd and GPU runtime settings, without forwarding account credentials.
    inherit = """
        PATH USER LOGNAME SHELL LANG LC_ALL LC_CTYPE SYSTEMROOT WINDIR SYSTEMDRIVE COMSPEC
        USERNAME PROGRAMDATA PROGRAMFILES PROGRAMFILES(X86) PROGRAMW6432 PATHEXT
        NUMBER_OF_PROCESSORS PROCESSOR_ARCHITECTURE LD_LIBRARY_PATH DYLD_LIBRARY_PATH
        XDG_RUNTIME_DIR DBUS_SESSION_BUS_ADDRESS CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
        ROCR_VISIBLE_DEVICES GPU_DEVICE_ORDINAL VK_ICD_FILENAMES VK_DRIVER_FILES
    """.split()
    env = {key: os.environ[key] for key in inherit if key in os.environ}
    for key, directory in {
        "HOME": "home",
        "CFFIXED_USER_HOME": "home",
        "USERPROFILE": "home",
        "INFERSSD_HOME": "data",
        "LOCALAPPDATA": "local",
        "APPDATA": "roaming",
        "XDG_STATE_HOME": "state",
        "XDG_DATA_HOME": "share",
        "XDG_CACHE_HOME": "cache",
        "XDG_CONFIG_HOME": "config",
        "TMPDIR": "tmp",
        "TMP": "tmp",
        "TEMP": "tmp",
    }.items():
        path = root / directory
        path.mkdir(exist_ok=True)
        env[key] = str(path)
    return dict(
        env,
        INFERSSD_RESOURCES=str(resources.absolute()),
        HF_HUB_OFFLINE="1",
        PYTHONUTF8="1",
        NO_COLOR="1",
        NO_PROXY="127.0.0.1,localhost",
        no_proxy="127.0.0.1,localhost",
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", type=Path, required=True, help="installed executable")
    parser.add_argument("--resources", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True, help="first local GGUF shard")
    parser.add_argument(
        "--machine",
        type=Path,
        help="optional machine.json for this host (default: measure in isolation)",
    )
    parser.add_argument(
        "--require-backend", choices=DEVICE, help="check build capabilities and every engine log"
    )
    parser.add_argument("--revision", help="expected full installed Git revision")
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--prompt", default="What is two plus three? Reply with a single digit.")
    parser.add_argument("--expected", help="optional exact answer, e.g. 5")
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()
    if args.context <= 0 or not 0 < args.timeout < float("inf"):
        parser.error("expected a positive context and timeout")
    for key in ("cli", "model", "machine", "resources"):
        path = getattr(args, key)
        if path is not None and not path.is_file():
            parser.error(f"--{key} must name a local file")
    return args


def exercise(args, root, result):
    cli = str(args.cli.absolute())
    if os.name == "nt":
        require(args.cli.suffix.lower() == ".exe", "Use the package EXE")
    state = root / "data" / "state"
    runs = state / "runs"
    port = free_port()
    env = isolated(root, args.resources)
    version = subprocess.run(
        [cli, "--version", "--json"],
        env=env,
        cwd=root,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=args.timeout,
    )
    require(version.returncode == 0, "Could not query the installed CLI")
    info = json.loads(version.stdout)
    revision = info["revision"]
    require(re.fullmatch("[0-9a-f]{40}", revision), "Invalid installed revision")
    result["revision"] = revision
    if args.revision:
        require(revision == args.revision, "Installed revision differs from --revision")
    if args.require_backend:
        require(
            args.require_backend in info["capabilities"]["gpu_backends"],
            f"Installed build lacks {args.require_backend}",
        )
        result["backend"] = args.require_backend
        result["gpu_runs"] = []
    source = ["-m", str(args.model.absolute()), "--context", str(args.context)]
    if args.machine:
        profile = root / "machine.json"
        shutil.copyfile(args.machine, profile)
        source += ["--machine", str(profile)]
    target = ["--port", str(port)]
    index = state / f"serve-{port}.json"

    def listing():
        return set(runs.iterdir()) if runs.exists() else set()

    def invoke(command, options, answer=True, expected_code=0):
        name = command + (" --attach" if "--attach" in options else "")
        check_id = len(result["checks"])
        values = [cli, command, *target, *options]
        if answer:
            values.extend(["-p", args.prompt, "-n", "16"])
        t0 = time.monotonic()
        p = subprocess.run(
            values,
            check=False,
            env=env,
            cwd=root,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=args.timeout,
        )
        (root / f"command-{check_id}.log").write_bytes(p.stderr)
        require(p.returncode == expected_code, f"{name} returned {p.returncode}")
        if answer:
            text = p.stdout.decode("utf-8").strip()
            require(text, f"{name} did not answer")
            if args.expected is not None:
                require(text == args.expected, f"Unexpected response from {name}")
        elif expected_code == 0:
            report = json.loads(p.stdout)
            require(
                any(c["id"] == "service" and c["status"] == "pass" for c in report["checks"]),
                "doctor did not verify the service",
            )
        result["checks"].append(
            {
                "command": name,
                "exit": p.returncode,
                "wall_ms": round(1000 * (time.monotonic() - t0)),
            }
        )

    def stopped(run, command):
        receipt = read_json(run / "guardian-cleanup.json")
        require(
            receipt["worker_group_gone"] and receipt["cleanup_receipt_confirmed"],
            "Missing cleanup receipt",
        )
        ownership = read_json(run / "ownership.json")
        require(
            ownership["status"] == "passed"
            and ownership["server"]["owned_processes_gone"]
            and ownership["server"]["resource_scope_gone"],
            "Server cleanup not confirmed",
        )
        with socket.socket() as sock:
            sock.settimeout(1)
            require(sock.connect_ex(("127.0.0.1", port)) != 0, "Port still in use")

        if args.require_backend:
            evidence = gpu_evidence(run, args.require_backend)
            result["gpu_runs"].append({"command": command, **evidence})

    with (root / "owner.log").open("wb") as log:
        owner = subprocess.Popen(
            [cli, "serve", *source, *target],
            env=env,
            cwd=root,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            limit = time.monotonic() + args.timeout
            while not index.exists():
                require(owner.poll() is None, "Service exited before readiness")
                require(time.monotonic() < limit, "Service did not publish readiness")
                time.sleep(0.1)
            record = read_json(index)
            require(re.fullmatch("[a-f0-9]{32}", record["run_id"]), "Invalid run ID")
            run = runs / record["run_id"]
            require(listing() == {run}, "Unexpected run directory")
            pid = read_json(run / "server-state.json")["pid"]
            require(type(pid) is int and pid > 0, "Invalid server PID")
            invoke("doctor", ["--json"], False)
            for _ in range(2):
                invoke("chat", ["--attach"])
                require(
                    listing() == {run} and read_json(index) == record,
                    "Attached chat changed the set of runs",
                )
                require(
                    not (run / "STOP").exists() and owner.poll() is None,
                    "Attached chat stopped its owner",
                )
                status = read_json(run / "server-state.json")
                require(
                    status["pid"] == pid and status["returncode"] is None,
                    "Server changed after attachment",
                )
            result["same_process_and_run"] = True
        finally:
            # Only this test's isolated home is eligible for the owner's stop request.
            if owner.poll() is None:
                for d in listing():
                    if (
                        d.is_dir()
                        and not d.is_symlink()
                        and d.resolve().parent == runs.resolve()
                        and re.fullmatch("[a-f0-9]{32}", d.name)
                    ):
                        (d / "STOP").touch()
                try:
                    owner.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    owner.terminate()
                    owner.wait(timeout=30)
    require(owner.returncode == 0, "Service owner failed to exit cleanly")
    stopped(run, "serve")
    before = listing()
    invoke("chat", ["--attach", "-p", args.prompt], False, 1)
    require(listing() == before, "Failed attachment created a run")
    for command in ("chat", "cli"):
        before = listing()
        invoke(command, source)
        added = listing() - before
        require(len(added) == 1, f"Expected exactly one temporary {command} run")
        stopped(added.pop(), command)
    result["normal_cleanups"] = 3


def main():
    args = parse_args()
    root = Path(tempfile.mkdtemp(prefix="inferssd-smoke-")).resolve()
    result = {"schema_version": 1, "passed": False, "checks": []}
    try:
        exercise(args, root, result)
    except (KeyboardInterrupt, Exception) as error:
        result["error"] = str(error) if isinstance(error, Failure) else type(error).__name__
        print("Failed. Private diagnostics retained in", root, file=sys.stderr)
    else:
        result["passed"] = True
        shutil.rmtree(root)
    print(json.dumps(result))
    return int(not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
