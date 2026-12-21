"""Run a benchmark in an 11 GiB cgroup v2 scope and retain failure evidence.

Adapted from ssdiffuse (https://github.com/samuelyeung03/ssdiffuse),
Copyright 2026 Samuel Man Hin Yeung, licensed under Apache-2.0.
Modified for InferSSD integration (Python 3.9+ typing and Windows-safe imports).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import tempfile
from uuid import uuid4

from inferssd.diffusion.telemetry import (
    GPUSample,
    NvidiaSMISampler,
    parse_nvidia_smi_csv,
)
from inferssd.platform.resources import (
    inspect_linux_cgroup_scope,
    systemd_memory_scope_command,
)

try:
    import resource as _resource
except ImportError:  # pragma: no cover - Windows
    _resource = None  # type: ignore[assignment]

LIMIT_BYTES = 11 * 2**30
CGROUP_ROOT = Path("/sys/fs/cgroup")
GPU_FIELDS = (
    "timestamp",
    "memory.used",
    "utilization.gpu",
    "temperature.gpu",
    "power.draw",
    "clocks.sm",
    "clocks.mem",
    "clocks_event_reasons.active",
)
HOST_FIELDS = (
    "monotonic_s",
    "pid",
    "vm_rss_bytes",
    "vm_hwm_bytes",
    "memory.current",
    "memory.peak",
    "oom_kill",
)
OUTPUT_ENV = "STAGE1_OUTPUT_DIR"
SCOPE_ENV = "STAGE1_CGROUP"
LIMIT_ENV = "STAGE1_LIMIT_BYTES"


def write_json(path: Path, value: Dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def read_json(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return {}


def parse_cgroup_path(content: str) -> str:
    for line in content.splitlines():
        fields = line.split(":", 2)
        if len(fields) == 3 and fields[:2] == ["0", ""] and fields[2].startswith("/"):
            return fields[2]
    raise ValueError("no unified cgroup v2 membership in /proc/<pid>/cgroup")


def pid_cgroup(pid: Union[int, str] = "self") -> Path:
    membership = parse_cgroup_path(Path(f"/proc/{pid}/cgroup").read_text())
    group = CGROUP_ROOT / membership.lstrip("/")
    if group.is_dir():
        return group
    # Bind-mounted delegated hierarchies can expose the scope root at /sys/fs/cgroup.
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        fields, _, filesystem = line.partition(" - ")
        parts = fields.split()
        if not filesystem.startswith("cgroup2 ") or parts[4] != str(CGROUP_ROOT):
            continue
        root = parts[3].replace(r"\040", " ")
        if membership == root or membership.startswith(root.rstrip("/") + "/"):
            return CGROUP_ROOT / membership[len(root) :].lstrip("/")
    return group


def parse_memory_events(content: str) -> Dict[str, int]:
    return {key: int(value) for key, value in (line.split() for line in content.splitlines() if line)}


def parse_proc_status(content: str) -> Dict[str, int]:
    result: Dict[str, int] = {}
    keys = {"VmRSS": "vm_rss_bytes", "VmHWM": "vm_hwm_bytes"}
    for line in content.splitlines():
        key, _, value = line.partition(":")
        if key in keys:
            amount, unit = value.split()
            if unit != "kB":
                raise ValueError(f"unexpected /proc status unit: {unit}")
            result[keys[key]] = int(amount) * 1024
    return result


def _sample_to_csv_row(sample: GPUSample, timestamp: str) -> Dict[str, str]:
    def _fmt(value: Any) -> str:
        return "N/A" if value is None else str(value)

    mask = (
        sample.clocks_event_reasons_raw
        if sample.clocks_event_reasons_raw is not None
        else (
            hex(sample.clocks_event_reasons_active)
            if sample.clocks_event_reasons_active is not None
            else "N/A"
        )
    )
    return {
        "timestamp": timestamp,
        "memory.used": _fmt(sample.memory_used_mib),
        "utilization.gpu": _fmt(sample.utilization_pct),
        "temperature.gpu": _fmt(sample.temperature_c),
        "power.draw": _fmt(sample.power_w),
        "clocks.sm": _fmt(sample.sm_clock_mhz),
        "clocks.mem": _fmt(sample.mem_clock_mhz),
        "clocks_event_reasons.active": mask,
    }


def parse_gpu_csv(content: str) -> List[Dict[str, str]]:
    """Parse timestamp-prefixed GPU CSV rows via inferssd.diffusion.telemetry.parse_nvidia_smi_csv."""
    rows: List[Dict[str, str]] = []
    for raw_row in csv.reader(content.splitlines(), skipinitialspace=True):
        if len(raw_row) < len(GPU_FIELDS):
            continue
        ts = raw_row[0].strip()
        used, util, temp, power, sm, mem = (cell.strip() for cell in raw_row[1:7])
        mask = ",".join(cell.strip() for cell in raw_row[7:])
        # Reorder into parse_nvidia_smi_csv's field order with an empty index column so
        # multi-value comma-separated masks in the trailing field stay unambiguous.
        reordered = f", {sm}, {mem}, {power}, {temp}, {util}, {used}, {mask}"
        for sample in parse_nvidia_smi_csv(reordered):
            rows.append(_sample_to_csv_row(sample, ts))
    return rows


def read_text(path: Path) -> Optional[str]:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def cgroup_snapshot(group: Path) -> Dict[str, Any]:
    snapshot: Dict[str, Any] = {}
    for name in (
        "memory.current",
        "memory.peak",
        "memory.max",
        "memory.swap.current",
        "memory.swap.peak",
        "memory.swap.max",
        "memory.events",
        "memory.stat",
        "io.stat",
    ):
        value = read_text(group / name)
        if value is not None:
            parsed: Any = value
            if name in ("memory.events", "memory.stat"):
                parsed = parse_memory_events(value)
            elif value.isdecimal():
                parsed = int(value)
            snapshot[name] = parsed
    return snapshot


def verify_limits(
    group: Path,
    snapshot: Optional[Dict[str, Any]] = None,
    root: Path = CGROUP_ROOT,
    *,
    limit_bytes: int = LIMIT_BYTES,
) -> Dict[str, Any]:
    """Verify cgroup v2 memory limits using InferSSD's shared platform.resources contract.

    Checks leaf memory.max, memory.swap.max == 0, memory.peak availability, ancestor
    memory.max / memory.swap.max bounds, and ancestor + leaf memory.events oom/oom_kill
    counters via ``inferssd.platform.resources.inspect_linux_cgroup_scope``.
    """
    if snapshot is not None:
        if (snapshot.get("memory.max"), snapshot.get("memory.swap.max")) != (limit_bytes, 0):
            raise RuntimeError(
                f"{group} has memory.max={snapshot.get('memory.max')} and "
                f"memory.swap.max={snapshot.get('memory.swap.max')}; expected {limit_bytes} and 0"
            )
        if "memory.peak" not in snapshot:
            raise RuntimeError(f"{group} lacks cgroup v2 memory.peak counter")
    rel = "/" + str(group.relative_to(root)).lstrip("/") if group != root else "/"
    with tempfile.TemporaryDirectory() as tmpdir:
        proc_file = Path(tmpdir) / "cgroup"
        proc_file.write_text(f"0::{rel}\n", encoding="utf-8")
        return inspect_linux_cgroup_scope(
            limit_bytes,
            mount=root,
            proc_cgroup_path=proc_file,
        )


def worker(
    output: Path,
    command: List[str],
    mode: str,
    *,
    limit_bytes: Optional[int] = None,
) -> int:
    """Stay in the scope through the final read, including after a child OOM kill."""
    expected_limit = (
        limit_bytes
        if limit_bytes is not None
        else int(os.environ.get(LIMIT_ENV, str(LIMIT_BYTES)))
    )
    state_path = output / "scope_state.json"
    state: Dict[str, Any] = {"mode": mode, "supervisor_pid": os.getpid()}
    status = 125
    try:
        group = pid_cgroup()
        before = cgroup_snapshot(group)
        baseline = inspect_linux_cgroup_scope(expected_limit)
        state.update(
            cgroup_path=str(group),
            before=before,
            before_ancestors=baseline["ancestors"],
        )
        state["limits_verified"] = True
        write_json(state_path, state)
        env = {
            **os.environ,
            OUTPUT_ENV: str(output),
            SCOPE_ENV: str(group),
            LIMIT_ENV: str(expected_limit),
        }
        with subprocess.Popen(command, env=env) as child:
            state["pid"] = child.pid
            write_json(state_path, state)
            status = child.wait()
        state["returncode"] = status
        if _resource is not None:
            state["reaped_peak_rss_bytes"] = (
                _resource.getrusage(_resource.RUSAGE_CHILDREN).ru_maxrss * 1024
            )
    except (OSError, RuntimeError, ValueError) as error:
        state["error"] = str(error)
        status = 125
    finally:
        if "cgroup_path" in state:
            state["after"] = cgroup_snapshot(Path(state["cgroup_path"]))
            if state.get("limits_verified") and "before_ancestors" in state:
                try:
                    after_scope = inspect_linux_cgroup_scope(
                        expected_limit,
                        baseline={"ancestors": state["before_ancestors"]},
                        allow_oom_change=True,
                    )
                    state["after_ancestors"] = after_scope["ancestors"]
                    state["oom_deltas"] = after_scope["oom_deltas"]
                except (OSError, RuntimeError, ValueError) as after_error:
                    state["after_scope_error"] = str(after_error)
                    state["limits_verified"] = False
                    state.setdefault("error", str(after_error))
                    if status == 0:
                        status = 125
        write_json(state_path, state)
    return status if status >= 0 else 128 - status


def run_scope(
    command: List[str],
    output: Path,
    gpu: str = "0",
    *,
    seed: Optional[Dict[str, Any]] = None,
    allow_existing_scope: bool = False,
    memory_limit_gib: int = 11,
) -> int:
    if type(memory_limit_gib) is not int or memory_limit_gib < 1:
        raise ValueError("memory_limit_gib must be a positive integer")
    limit_bytes = memory_limit_gib * 2**30
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    # A directory is a run identity. Refuse to replace an earlier run or reuse disk groups.
    if any(output.iterdir()):
        raise FileExistsError(f"run output must be empty: {output}")
    unit = f"inferssd-diffusion-{uuid4().hex}.scope"
    uid = os.geteuid() if hasattr(os, "geteuid") else 1000
    launch = [
        *systemd_memory_scope_command(limit_bytes, uid=uid, unit=unit),
        "-p",
        "MemoryAccounting=yes",
        "-p",
        "IOAccounting=yes",
        "-p",
        "OOMPolicy=continue",
        "--",
    ]
    shim = [sys.executable, str(Path(__file__).resolve()), "_worker", str(output)]
    errors: List[str] = []
    gpu_failure: Optional[str] = None
    sampler = NvidiaSMISampler(gpu=gpu, timeout_s=2.0)
    samples = 0
    peaks: Dict[str, int] = {}
    scope_state: Dict[str, Any] = {}
    returncode = 125
    started = time.monotonic()

    def observe(process: subprocess.Popen) -> int:  # type: ignore[type-arg]
        nonlocal samples, gpu_failure, scope_state
        next_poll = time.monotonic()
        while process.poll() is None:
            now = time.monotonic()
            if now < next_poll:
                try:
                    return process.wait(timeout=next_poll - now)
                except subprocess.TimeoutExpired:
                    pass
            stamp = time.monotonic()
            next_poll = stamp + 1
            scope_state = read_json(output / "scope_state.json")
            pid = scope_state.get("pid")
            group = scope_state.get("cgroup_path")
            memory = cgroup_snapshot(Path(group)) if group else {}
            proc_text = read_text(Path(f"/proc/{pid}/status")) if pid else None
            host: Dict[str, Any] = parse_proc_status(proc_text) if proc_text else {}
            host.update(
                {
                    "monotonic_s": stamp,
                    "pid": pid,
                    "memory.current": memory.get("memory.current"),
                    "memory.peak": memory.get("memory.peak"),
                    "oom_kill": memory.get("memory.events", {}).get("oom_kill"),
                }
            )
            for name in ("vm_rss_bytes", "vm_hwm_bytes", "memory.current", "memory.peak", "oom_kill"):
                value = host.get(name)
                if value is not None:
                    peaks[name] = max(peaks.get(name, 0), value)
            try:
                utc_now = datetime.now(timezone.utc).strftime("%Y/%m/%d %H:%M:%S.%f")[:-3]
                gpu_rows = [_sample_to_csv_row(sample, utc_now) for sample in sampler.sample()]
                samples += len(gpu_rows)
                if not gpu_rows:
                    gpu_failure = "nvidia-smi produced no parseable GPU row"
            except (OSError, subprocess.SubprocessError, ValueError) as error:
                diagnostics = (
                    getattr(error, "stderr", None)
                    or getattr(error, "stdout", None)
                    or str(error)
                )
                gpu_failure = (
                    diagnostics.decode(errors="replace").strip()
                    if isinstance(diagnostics, bytes)
                    else diagnostics.strip()
                )
                gpu_rows = []
            writer.writerows({**row, **host} for row in (gpu_rows or [{}]))
            telemetry_file.flush()
        return process.returncode

    with (output / "gpu_telemetry.csv").open("w", newline="") as telemetry_file, (
        output / "run.log"
    ).open("w") as log:
        writer = csv.DictWriter(telemetry_file, fieldnames=(*GPU_FIELDS, *HOST_FIELDS))
        writer.writeheader()
        telemetry_file.flush()
        for mode in ("systemd_user_scope", "existing_scope"):
            if mode == "existing_scope" and not allow_existing_scope:
                break
            invocation = (launch if mode == "systemd_user_scope" else []) + shim + [mode, *command]
            try:
                with subprocess.Popen(
                    invocation,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu, LIMIT_ENV: str(limit_bytes)},
                    start_new_session=True,
                ) as process:
                    try:
                        returncode = observe(process)
                    except BaseException:
                        if hasattr(os, "killpg"):
                            try:
                                os.killpg(process.pid, signal.SIGTERM)
                            except ProcessLookupError:
                                pass
                        if mode == "systemd_user_scope":
                            subprocess.run(
                                ["systemctl", "--user", "stop", unit],
                                check=False,
                                stdout=log,
                                stderr=log,
                                timeout=15,
                            )
                        raise
            except KeyboardInterrupt:
                errors.append("benchmark interrupted")
                returncode = 130
                scope_state = read_json(output / "scope_state.json")
                break
            except OSError as error:
                errors.append(str(error))
            scope_state = read_json(output / "scope_state.json")
            if scope_state.get("after_scope_error"):
                errors.append(str(scope_state["after_scope_error"]))
                break
            if scope_state.get("limits_verified"):
                break
            errors.append(
                scope_state.get("error")
                or f"{mode} failed before benchmark launch (exit {returncode}); see run.log"
            )

    before = scope_state.get("before", {})
    after = scope_state.get("after", {})
    before_oom = before.get("memory.events", {}).get("oom_kill")
    end_oom = after.get("memory.events", {}).get("oom_kill", peaks.get("oom_kill"))
    oom_delta = (
        max(0, end_oom - before_oom) if before_oom is not None and end_oom is not None else None
    )
    peak_cgroup = max(
        (
            v
            for v in (
                after.get("memory.peak"),
                peaks.get("memory.peak"),
                peaks.get("memory.current"),
            )
            if isinstance(v, int)
        ),
        default=None,
    )
    after_scope_error = scope_state.get("after_scope_error")
    verified = bool(scope_state.get("limits_verified")) and not after_scope_error
    summary = {
        **scope_state,
        "limits_verified": verified,
        "unit": unit,
        "expected_memory_max_bytes": limit_bytes,
        "expected_swap_max_bytes": 0,
        "oom_kill_delta": oom_delta,
        "peak_cgroup_bytes": peak_cgroup,
        "peak_sampled_process_rss_bytes": peaks.get("vm_rss_bytes"),
        "peak_sampled_process_hwm_bytes": peaks.get("vm_hwm_bytes"),
        "gpu_samples": samples,
        "gpu_selector": gpu,
        "gpu_error": gpu_failure,
        "gpu_event_query": GPU_FIELDS[-1],
        "sample_interval_s": 1,
        "diagnostics": errors,
        "wall_s": time.monotonic() - started,
    }
    write_json(output / "cgroup_summary.json", summary)
    result = {
        "schema_version": 1,
        "implementation": "faithful_protocol_replica",
        "implementation_applied": False,
        "scope": "steady_5_step_projected",
        "workload": "external_command",
        **(seed or {}),
        **read_json(output / "driver_result.json"),
        "command": command,
        "hostname": socket.gethostname(),
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "limits_verified": verified,
        "wrapper_returncode": returncode,
        "oom_kill_delta": oom_delta,
    }
    if oom_delta:
        result["status"] = "oom"
    elif returncode == 130 and "benchmark interrupted" in errors:
        result["status"] = "interrupted"
    elif after_scope_error:
        result["status"] = "failed"
        result.setdefault("error", str(after_scope_error))
        if returncode == 0:
            returncode = 125
            result["wrapper_returncode"] = returncode
    elif not verified:
        result["status"] = "cgroup_unavailable"
        if returncode == 0:
            returncode = 125
            result["wrapper_returncode"] = returncode
    elif result.get("status") in ("unavailable", "cuda_oom", "failed"):
        pass
    elif returncode:
        result["status"] = "failed"
    elif result.get("status") == "running":
        result.update(status="failed", wrapper_returncode=1)
        returncode = 1
    else:
        result.setdefault("status", "pass")
    write_json(output / "result.json", result)
    if errors:
        print("\n".join(errors), file=sys.stderr)
    return returncode or (1 if result["status"] in ("oom", "failed", "cgroup_unavailable") else 0)


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "_worker":
        return worker(Path(sys.argv[2]), sys.argv[4:], sys.argv[3])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--gpu", default="0", help="physical NVIDIA GPU index or UUID")
    parser.add_argument(
        "--allow-existing-scope",
        action="store_true",
        help="fall back only after verifying the current cgroup has the required limits",
    )
    parser.add_argument(
        "--memory-limit-gib",
        type=int,
        default=11,
        help="cgroup v2 MemoryMax cap in GiB (default: 11)",
    )
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.memory_limit_gib < 1:
        parser.error("--memory-limit-gib must be a positive integer")
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("a benchmark command is required after --")
    return run_scope(
        command,
        args.output_dir,
        args.gpu,
        allow_existing_scope=args.allow_existing_scope,
        memory_limit_gib=args.memory_limit_gib,
    )


if __name__ == "__main__":
    raise SystemExit(main())
