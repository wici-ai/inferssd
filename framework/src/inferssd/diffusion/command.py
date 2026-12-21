"""The ``inferssd diffusion`` command: isolated direct-read benchmark and environment probe.

Adapted from github.com/samuelyeung03/ssdiffuse (Copyright 2026 Samuel Man Hin Yeung,
Apache License 2.0) for InferSSD with native I/O backend selection and environment probing.
"""

from __future__ import annotations

import argparse
import importlib
import json
import mmap
import os
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import Any, Optional, Union

from inferssd.configuration.settings import host_platform

from .config import (
    MIB,
    DirectIOConfig,
    ReadStats,
    derive_direct_io_config,
    load_storage_profile,
)
from .direct_reader import DirectReader, FileRange, buffer_skew
from .native_io import NativeIOBackend, discover_native_io_library


def isolated_read(
    path: Path,
    config: DirectIOConfig,
    *,
    offset: int = 0,
    nbytes: Optional[int] = None,
    window_bytes: Optional[int] = None,
) -> dict[str, Union[str, bool, int, float, None]]:
    """Scan a file range into one bounded, reusable aligned buffer."""
    size = path.stat().st_size
    if nbytes is None:
        nbytes = size - offset
    if offset < 0 or nbytes <= 0 or offset + nbytes > size:
        raise ValueError("select a nonempty range within the file")
    if window_bytes is None:
        chunk = config.chunk_bytes
        assert chunk is not None
        window_bytes = chunk * config.effective_ring_depth
    align = config.effective_alignment_bytes
    if window_bytes <= 0 or window_bytes % align:
        raise ValueError(f"window_bytes must be a positive multiple of {align}")

    capacity = FileRange(path, offset, min(nbytes, window_bytes)).span_for(align)
    counts = ReadStats()
    with (
        DirectReader(config) as reader,
        mmap.mmap(-1, capacity + align - 1) as scratch,
        memoryview(scratch) as raw,
    ):
        skew = buffer_skew(raw, align)
        with raw[skew : skew + capacity] as aligned:
            active_backend = reader.active_backend
            start = perf_counter()
            for relative in range(0, nbytes, window_bytes):
                source = FileRange(path, offset + relative, min(window_bytes, nbytes - relative))
                counts += reader.read_aligned_into(source, aligned)
            elapsed = perf_counter() - start
    return {
        "path": str(path),
        "offset": offset,
        "io_backend": active_backend,
        "num_workers": config.num_workers,
        "ring_depth": config.effective_ring_depth,
        "chunk_bytes": config.chunk_bytes,
        "strict_direct": config.strict_direct,
        "window_bytes": window_bytes,
        "seconds": elapsed,
        "logical_gb_s": counts.logical_bytes / elapsed / 1e9 if elapsed > 0 else 0.0,
        **asdict(counts),
    }


def probe_environment(*, native_lib_path: Optional[str] = None) -> dict[str, Any]:
    """Inspect OS direct-I/O support, native ring library availability, and CUDA devices."""
    lib_path = discover_native_io_library(native_lib_path)
    native_backend: Optional[str] = None
    native_error: Optional[str] = None
    if lib_path is not None:
        try:
            with NativeIOBackend(lib_path, ring_depth=4) as native:
                native_backend = native.backend_name
        except (OSError, RuntimeError, ValueError) as error:
            native_error = str(error)
    elif native_lib_path is not None:
        native_error = f"native direct-I/O library not found: {native_lib_path}"

    cuda_available = False
    cuda_devices: list[dict[str, Any]] = []
    torch_version: Optional[str] = None
    try:
        torch: Any = importlib.import_module("torch")
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
    else:
        torch_version = str(getattr(torch, "__version__", ""))
        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            for index in range(int(torch.cuda.device_count())):
                props = torch.cuda.get_device_properties(index)
                free_bytes: Optional[int] = None
                total_bytes = int(props.total_memory)
                try:
                    free_mem, total_mem = torch.cuda.mem_get_info(index)
                    free_bytes = int(free_mem)
                    total_bytes = int(total_mem)
                except RuntimeError:
                    pass
                cuda_devices.append(
                    {
                        "index": index,
                        "name": str(props.name),
                        "capability": f"{props.major}.{props.minor}",
                        "total_memory_bytes": total_bytes,
                        "free_memory_bytes": free_bytes,
                    }
                )

    return {
        "platform": host_platform(),
        "sys_platform": sys.platform,
        "python_version": sys.version.split()[0],
        "o_direct_available": hasattr(os, "O_DIRECT"),
        "preadv_available": hasattr(os, "preadv"),
        "native_io_library": lib_path,
        "native_io_backend": native_backend,
        "native_io_error": native_error,
        "torch_version": torch_version,
        "cuda_available": cuda_available,
        "cuda_devices": cuda_devices,
    }


def add_diffusion_command(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Register the ``inferssd diffusion`` subcommand and its subparsers."""
    diffusion = commands.add_parser(
        "diffusion",
        help="direct NVMe weight prefetch utilities and environment probes for diffusion models",
        description="Run direct NVMe read benchmarks or inspect direct-I/O and CUDA readiness.",
    )
    subcommands = diffusion.add_subparsers(dest="diffusion_command", required=True)

    read = subcommands.add_parser(
        "isolated-read",
        help="scan a file with each requested worker count using direct I/O",
    )
    read.add_argument("path", type=Path)
    read.add_argument("--workers", nargs="+", type=int, default=[1])
    read.add_argument(
        "--ring-depth",
        type=int,
        default=None,
        help="native OS read-ring queue depth (default: derived from --profile or fallback)",
    )
    read.add_argument(
        "--profile",
        type=Path,
        default=None,
        help="machine profile JSON from `inferssd profile` to derive chunk size and ring depth",
    )
    read.add_argument(
        "--chunk-mib", type=int, help="use the same chunk size for every worker count"
    )
    read.add_argument(
        "--window-mib",
        type=int,
        default=None,
        help="maximum logical bytes per read window in MiB (default: one ring wave)",
    )
    read.add_argument("--offset", type=int, default=0, help="starting file byte offset")
    read.add_argument("--bytes", type=int, dest="nbytes", help="number of logical bytes to scan")
    read.add_argument(
        "--allow-fallback",
        action="store_true",
        help="count buffered reads if direct I/O is unavailable",
    )
    read.add_argument(
        "--io-backend",
        choices=("native", "python"),
        default="native",
        help="select native OS read ring (default) or explicit Python os.preadv reference baseline",
    )
    read.add_argument(
        "--native-lib",
        dest="native_lib_path",
        default=None,
        help="explicit path to libinferssd_io shared library",
    )

    probe = subcommands.add_parser(
        "probe",
        help="report OS direct-I/O support, native read-ring library, and CUDA devices as JSON",
    )
    probe.add_argument(
        "--native-lib",
        dest="native_lib_path",
        default=None,
        help="explicit path to libinferssd_io shared library",
    )


add_command = add_diffusion_command


def run(args: argparse.Namespace) -> int:
    """Execute a parsed ``inferssd diffusion`` command."""
    subcommand = getattr(args, "diffusion_command", None)
    if subcommand == "isolated-read":
        storage = (
            load_storage_profile(args.profile, model_paths=[str(args.path)])
            if args.profile is not None
            else None
        )
        explicit_window = None if args.window_mib is None else args.window_mib * MIB
        for workers in args.workers:
            derived = derive_direct_io_config(
                storage,
                workload_span_bytes=explicit_window,
                strict_direct=not args.allow_fallback,
                io_backend=args.io_backend,
                native_lib_path=args.native_lib_path,
                num_workers=workers,
            )
            config = DirectIOConfig(
                num_workers=derived.num_workers,
                chunk_bytes=(
                    derived.chunk_bytes if args.chunk_mib is None else args.chunk_mib * MIB
                ),
                ring_depth=(derived.ring_depth if args.ring_depth is None else args.ring_depth),
                alignment_bytes=derived.alignment_bytes,
                strict_direct=derived.strict_direct,
                io_backend=derived.io_backend,
                native_lib_path=derived.native_lib_path,
            )
            chunk = config.chunk_bytes
            assert chunk is not None
            window_bytes = (
                explicit_window
                if explicit_window is not None
                else chunk * config.effective_ring_depth
            )
            result = isolated_read(
                args.path,
                config,
                offset=args.offset,
                nbytes=args.nbytes,
                window_bytes=window_bytes,
            )
            print(json.dumps(result, sort_keys=True))
        return 0
    if subcommand == "probe":
        report = probe_environment(native_lib_path=args.native_lib_path)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    raise ValueError(f"unknown diffusion subcommand: {subcommand!r}")


run_diffusion = run


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Standalone CLI entrypoint for diffusion prefetch commands."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    add_diffusion_command(commands)
    args = parser.parse_args(["diffusion", *(list(sys.argv[1:]) if argv is None else list(argv))])
    try:
        return run(args)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"diffusion: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
