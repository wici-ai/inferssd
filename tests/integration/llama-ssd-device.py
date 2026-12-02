# SPDX-License-Identifier: Apache-2.0
"""Exercise the packaged InferSSD out-of-core server and record device evidence."""

import argparse
import ctypes
import json
import os
import platform
import re
import signal
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

MIB = 1024**2
HOST = "127.0.0.1"
LOCAL = build_opener(ProxyHandler({}))
ROUTE = re.compile(
    r"InferSSD SSD streaming \(CPU\): gguf_bytes=(\d+), weight_budget_bytes=(\d+), "
    r"physical_available_bytes=(\d+), physical_total_bytes=(\d+)"
)
SSD_IO = re.compile(r"InferSSD SSD I/O (\{[^\n]*\})")
SPLIT = re.compile(r"(.+)-(\d{5})-of-(\d{5})(\.gguf)", re.IGNORECASE)


def windows_api(library, name, result, arguments):
    function = getattr(ctypes.WinDLL(library, use_last_error=True), name)
    function.restype = result
    function.argtypes = arguments
    return function


def allocated_bytes(path, info):
    if sys.platform != "win32":
        return info.st_blocks * 512
    function = windows_api(
        "kernel32",
        "GetCompressedFileSizeW",
        ctypes.c_uint32,
        [ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_uint32)],
    )
    high = ctypes.c_uint32()
    ctypes.set_last_error(0)
    low = function(str(path), ctypes.byref(high))
    if low == 0xFFFFFFFF and ctypes.get_last_error():
        raise ctypes.WinError(ctypes.get_last_error())
    return (high.value << 32) | low


def model_files(model, shards):
    # Keep the supplied filename for finding split siblings even if individual
    # Hugging Face cache files are symlinks to content-addressed blobs.
    split = SPLIT.fullmatch(model.name)
    paths = [model]
    extra_by_name = {path.name: path for path in shards}
    if len(extra_by_name) != len(shards) or model.name in extra_by_name:
        raise ValueError("duplicate GGUF shard filename")
    if split:
        prefix, index, total, suffix = split.groups()
        if int(index) != 1 or not 1 <= int(total) <= 65535:
            raise ValueError("supply the first model shard")
        for i in range(2, int(total) + 1):
            name = f"{prefix}-{i:05d}-of-{total}{suffix}"
            paths.append(extra_by_name.pop(name, model.with_name(name)))
    paths.extend(extra_by_name.values())

    files = []
    for path in paths:
        resolved = path.resolve(strict=True)
        if not resolved.is_file():
            raise ValueError(f"not a regular GGUF file: {path}")
        with resolved.open("rb") as stream:
            header = stream.read(24)
        if not (len(header) == 24 and header[:4] == b"GGUF"):
            raise ValueError(f"invalid GGUF header: {path}")
        orders = (struct.unpack(order + "IQQ", header[4:]) for order in ("<", ">"))
        if not any(1 <= version <= 3 and count > 0 for version, count, _ in orders):
            raise ValueError(f"GGUF has no usable tensor metadata: {path}")
        info = resolved.stat()
        files.append(
            {
                "name": path.name,
                "size_bytes": info.st_size,
                "allocated_bytes": allocated_bytes(resolved, info),
            }
        )
    return files


def physical_memory():
    if sys.platform == "win32":

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_uint32),
                ("load", ctypes.c_uint32),
                ("total", ctypes.c_uint64),
                ("available", ctypes.c_uint64),
                ("remaining", ctypes.c_uint64 * 5),
            ]

        status = MemoryStatus(length=ctypes.sizeof(MemoryStatus))
        query = windows_api(
            "kernel32",
            "GlobalMemoryStatusEx",
            ctypes.c_int,
            [ctypes.POINTER(MemoryStatus)],
        )
        if not query(ctypes.byref(status)):
            raise ctypes.WinError(ctypes.get_last_error())
        return status.total, status.available

    total = int(
        subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.memsize"], timeout=10)
    )
    vm = subprocess.check_output(["/usr/bin/vm_stat"], text=True, timeout=10)
    page_size = int(re.search(r"page size of (\d+) bytes", vm)[1])
    pages = {
        k: int(v) for k, v in re.findall(r"^([^:\n]+):\s*(\d+)\.$", vm, re.MULTILINE)
    }
    inactive_files = max(0, pages["Pages inactive"] - pages["Anonymous pages"])
    return total, (
        pages["Pages free"] + pages["Pages speculative"] + inactive_files
    ) * page_size


def listener_pid(port):
    if sys.platform == "win32":
        output = subprocess.check_output(
            ["netstat", "-ano", "-p", "tcp"], text=True, errors="replace", timeout=20
        )
        address = f"{HOST}:{port}"
        candidates = {
            int(columns[-1])
            for line in output.splitlines()
            if len(columns := line.split()) == 5
            and columns[:3] == ["TCP", address, "0.0.0.0:0"]
        }
    else:
        output = subprocess.check_output(
            ["/usr/sbin/lsof", "-nP", f"-iTCP@{HOST}:{port}", "-sTCP:LISTEN", "-Fp"],
            text=True,
            timeout=20,
        )
        candidates = {int(pid) for pid in re.findall(r"^p(\d+)$", output, re.MULTILINE)}
    if len(candidates) != 1:
        raise RuntimeError(f"cannot identify the SSD server listening on {HOST}:{port}")
    return candidates.pop()


def windows_process(pid):
    class ProcessMemory(ctypes.Structure):
        _fields_ = [
            ("length", ctypes.c_uint32),
            ("faults", ctypes.c_uint32),
            ("peak_working_set", ctypes.c_size_t),
            ("working_set", ctypes.c_size_t),
            ("remaining", ctypes.c_size_t * 7),
        ]

    handle_type = ctypes.c_void_p
    integer = ctypes.c_uint32
    open_process = windows_api(
        "kernel32", "OpenProcess", handle_type, [integer, ctypes.c_int, integer]
    )
    close = windows_api("kernel32", "CloseHandle", ctypes.c_int, [handle_type])
    handle = open_process(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        query_memory = windows_api(
            "kernel32",
            "K32GetProcessMemoryInfo",
            ctypes.c_int,
            [handle_type, ctypes.POINTER(ProcessMemory), integer],
        )
        counters = ProcessMemory(length=ctypes.sizeof(ProcessMemory))
        if not query_memory(handle, ctypes.byref(counters), counters.length):
            raise ctypes.WinError(ctypes.get_last_error())
        query_path = windows_api(
            "kernel32",
            "QueryFullProcessImageNameW",
            ctypes.c_int,
            [handle_type, integer, ctypes.c_wchar_p, ctypes.POINTER(integer)],
        )
        image = ctypes.create_unicode_buffer(32768)
        length = integer(len(image))
        if not query_path(handle, 0, image, ctypes.byref(length)):
            raise ctypes.WinError(ctypes.get_last_error())
        return {
            "pid": pid,
            "executable": image.value,
            "resident_bytes": counters.working_set,
            "peak_bytes": counters.peak_working_set,
            "peak_measure": "lifetime peak working set",
        }
    finally:
        close(handle)


def darwin_process(pid):
    class Usage(ctypes.Structure):
        # rusage_info_v4, declared by the macOS SDK in sys/resource.h.
        _fields_ = [
            ("uuid", ctypes.c_uint8 * 16),
            ("before_resident", ctypes.c_uint64 * 6),
            ("resident", ctypes.c_uint64),
            ("physical_footprint", ctypes.c_uint64),
            ("before_disk_reads", ctypes.c_uint64 * 8),
            ("disk_read_bytes", ctypes.c_uint64),
            ("before_lifetime", ctypes.c_uint64 * 11),
            ("peak_footprint", ctypes.c_uint64),
            ("remaining", ctypes.c_uint64 * 6),
        ]

    proc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    proc.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    proc.proc_pidpath.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
    usage = Usage()
    image = ctypes.create_string_buffer(4096)
    if (
        proc.proc_pid_rusage(pid, 4, ctypes.byref(usage))
        or proc.proc_pidpath(pid, image, len(image)) <= 0
    ):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), f"pid {pid}")
    return {
        "pid": pid,
        "executable": os.fsdecode(image.value),
        "resident_bytes": usage.resident,
        "physical_footprint_bytes": usage.physical_footprint,
        "kernel_disk_read_bytes": usage.disk_read_bytes,
        "peak_bytes": usage.peak_footprint,
        "peak_measure": "lifetime peak physical footprint",
    }


def process_memory(pid):
    return windows_process(pid) if sys.platform == "win32" else darwin_process(pid)


def request(port, path, data=None, *, timeout=5):
    encoded = None if data is None else json.dumps(data).encode()
    query = Request(
        f"http://{HOST}:{port}/{path}", encoded, {"Content-Type": "application/json"}
    )
    with LOCAL.open(query, timeout=timeout) as response:
        return json.load(response)


def stop(process):
    if process.poll() is not None:
        return
    try:
        if sys.platform == "win32":
            process.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            os.killpg(process.pid, signal.SIGINT)
        process.wait(timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/pid", str(process.pid), "/t", "/f"],
                check=False,
                timeout=10,
            )
        else:
            os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=10)


def wait_for_server(process, port, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and process.poll() is None:
        try:
            if request(port, "health").get("status") == "ok":
                return
        except OSError:
            pass
        time.sleep(0.25)
    raise RuntimeError("SSD server did not become healthy")


def io_stats(log):
    return [
        json.loads(entry)
        for entry in SSD_IO.findall(log.read_text(encoding="utf-8", errors="replace"))
    ]


def launch_receipt(log):
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith('{"settings":'):
            return json.loads(line)
    return None


def check_model(args, command, model, shards, work, budget):
    with socket.socket() as reservation:
        reservation.bind((HOST, 0))
        port = reservation.getsockname()[1]

    argv = [
        command,
        "serve",
        "-m",
        str(model),
        "--no-mmproj",
        "--context",
        str(args.context),
        "--host",
        HOST,
        "--port",
        str(port),
    ]
    if budget is not None:
        argv.extend(["--ssd-weight-budget-mib", str(budget)])
    for shard in shards:
        argv.extend(["--shard", str(shard)])
    if args.resources is not None:
        argv.extend(["--resources", str(args.resources.resolve(strict=True))])
    env = dict(
        os.environ,
        INFERSSD_SSD_STATS="1",
        INFERSSD_HOME=str(work / "home"),
        LLAMA_ARG_LOG_VERBOSITY="4",
    )
    env.pop("INFERSSD_LLAMA_DIR", None)
    env.pop("INFERSSD_SSD_WEIGHT_BUDGET_BYTES", None)
    # Only on macOS is a new POSIX process group created via start_new_session.
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
    log = work / "server.log"
    with log.open("wb") as output:
        process = subprocess.Popen(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            env=env,
            creationflags=flags,
            start_new_session=sys.platform == "darwin",
        )
        try:
            wait_for_server(process, port, args.timeout)
            pid = listener_pid(port)
            before_memory = process_memory(pid)
            image = Path(before_memory["executable"])
            chosen = launch_receipt(log)
            native = chosen is not None
            if native:
                engine_log = Path(chosen["settings"]).parent / "server.log"
                expected = Path(
                    json.loads(engine_log.with_name("runtime.json").read_text())[
                        "argv"
                    ][0]
                )
                matching = image.resolve() == expected.resolve()
            else:
                engine_log = log
                matching = (
                    image.parent.name == "llama-ssd" and image.stem == "llama-server"
                )
            if not matching:
                raise RuntimeError(
                    f"listener was not the installed SSD server: {image}"
                )
            before_io = io_stats(engine_log)
            observations = [before_memory]
            payload = {
                "prompt": args.prompt,
                "n_predict": args.tokens,
                "temperature": 0,
                "seed": 7,
                "cache_prompt": False,
                "ignore_eos": True,
            }
            completions = []
            timings = []
            for _ in range(2):
                result = request(port, "completion", payload, timeout=args.timeout)
                if (
                    result.get("tokens_predicted") != args.tokens
                    or not result.get("content", "").strip()
                ):
                    raise RuntimeError(
                        "SSD server did not generate the requested nonempty completion"
                    )
                completions.append(result["content"])
                timings.append(result.get("timings"))
                observations.append(process_memory(pid))
            if completions[0] != completions[1]:
                raise RuntimeError("greedy SSD completions differ between requests")
            after_io = io_stats(engine_log)
            if native:
                (work / "engine.log").write_bytes(engine_log.read_bytes())
            if not after_io or len(after_io) <= len(before_io):
                raise RuntimeError("no direct SSD telemetry from inference")
            prior = (
                before_io[-1]
                if before_io
                else {"direct_read_bytes": 0, "direct_read_calls": 0}
            )
            direct = after_io[-1]
            for key in ("direct_read_calls", "direct_read_bytes"):
                direct[key + "_during_requests"] = direct[key] - prior[key]
                if direct[key + "_during_requests"] <= 0:
                    raise RuntimeError("inference did not read weights directly")
            return {
                "completion": {
                    "tokens": args.tokens,
                    "text": completions[0],
                    "deterministic": True,
                },
                "timings": timings,
                "direct_io": direct,
                "launch_ssd_weights": chosen.get("ssd_weights") if native else None,
                "server_process": {
                    **observations[-1],
                    "peak_bytes": max(row["peak_bytes"] for row in observations),
                    "sampled_peak_resident_bytes": max(
                        row["resident_bytes"] for row in observations
                    ),
                },
            }
        finally:
            stop(process)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", type=Path, help="installed inferssd executable")
    parser.add_argument(
        "model", type=Path, help="local GGUF or first of its numbered shards"
    )
    parser.add_argument(
        "evidence", type=Path, help="new directory for server log and evidence"
    )
    parser.add_argument(
        "--threshold",
        choices=("physical", "available", "configured"),
        default="physical",
        help="model must exceed physical RAM, available RAM at launch, or an explicit SSD budget",
    )
    parser.add_argument(
        "--budget-mib",
        type=int,
        help="explicit threshold for configured mode (default 8)",
    )
    parser.add_argument(
        "--shard",
        type=Path,
        action="append",
        default=[],
        help="relocated or extra GGUF shard, repeatable",
    )
    parser.add_argument(
        "--resources", type=Path, help="override the launcher engine descriptor"
    )
    parser.add_argument("--context", type=int, default=128)
    parser.add_argument(
        "--tokens", type=int, choices=range(4, 9), default=6, metavar="4..8"
    )
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument(
        "--timeout",
        type=float,
        default=300,
        help="seconds for startup and each request",
    )
    args = parser.parse_args()
    if sys.platform not in {"darwin", "win32"}:
        parser.error("run this acceptance test on macOS or Windows")
    if args.budget_mib is not None and args.threshold != "configured":
        parser.error("an explicit budget requires --threshold configured")
    budget = (
        (args.budget_mib if args.budget_mib is not None else 8)
        if args.threshold == "configured"
        else None
    )
    if (budget is not None and budget < 2) or args.context < 1 or args.timeout <= 0:
        parser.error(
            "budget must be at least 2 MiB, context and timeout must be positive"
        )

    command = str(args.command.expanduser().resolve(strict=True))
    model = args.model.expanduser().absolute()
    shards = [path.expanduser().absolute() for path in args.shard]
    if any("," in str(path) for path in shards):
        parser.error("shard paths cannot contain commas")
    files = model_files(model, shards)
    size = sum(file["size_bytes"] for file in files)
    allocated = sum(file["allocated_bytes"] for file in files)
    if budget is not None and min(size, allocated) <= budget * MIB:
        parser.error("the on-disk GGUF must exceed the configured SSD budget")
    work = args.evidence.expanduser().resolve()
    work.mkdir()
    physical_at_start, available_at_start = physical_memory()
    if args.threshold == "physical" and min(size, allocated) <= physical_at_start:
        parser.error("the on-disk GGUF must exceed physical RAM")

    report = check_model(args, command, model, shards, work, budget)
    route = ROUTE.search(
        (work / "server.log").read_text(encoding="utf-8", errors="replace")
    )
    selected = report.pop("launch_ssd_weights")
    if selected is not None:
        gguf_bytes = selected["resident_bytes"]
        weight_budget = selected["budget_mib"] * MIB
        available, physical = selected["available_memory_bytes"], physical_at_start
    elif route is not None:
        gguf_bytes, weight_budget, available, physical = map(int, route.groups())
    else:
        raise RuntimeError("InferSSD did not report selecting its SSD streaming path")
    threshold = {
        "physical": physical,
        "available": available,
        "configured": weight_budget,
    }[args.threshold]
    direct = report["direct_io"]
    if (
        not 0 < gguf_bytes <= size
        or min(size, allocated) <= threshold
        or physical != physical_at_start
        or not 0 < available <= physical
        or not 0 < weight_budget <= available
    ):
        raise RuntimeError(
            "GGUF or memory evidence contradicts the requested threshold"
        )
    if (
        direct["weight_budget_bytes"] != weight_budget
        or not 0 < direct["peak_weight_bytes"] <= weight_budget
        or (budget is not None and weight_budget != budget * MIB)
    ):
        raise RuntimeError(
            "the SSD executor exceeded or did not report the selected weight budget"
        )
    peak = report["server_process"]["peak_bytes"]
    if not 0 < peak < available:
        raise RuntimeError(
            "server memory was unavailable or exceeded available physical memory"
        )

    report.update(
        {
            "platform": platform.system(),
            "machine": platform.machine(),
            "model_files": files,
            "gguf_bytes": size,
            "allocated_bytes": allocated,
            "threshold": args.threshold,
            "threshold_bytes": threshold,
            "automatic_routing": budget is None,
            "physical_memory_bytes": physical,
            "available_memory_bytes_at_start": available_at_start,
            "available_memory_bytes_at_selection": available,
            "weight_budget_bytes": weight_budget,
        }
    )
    result = json.dumps(report, indent=2) + "\n"
    (work / "result.json").write_text(result, encoding="utf-8")
    print(result, end="")


if __name__ == "__main__":
    main()
