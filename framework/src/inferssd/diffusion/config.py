"""Configuration, storage-profile policy derivation, and per-layer telemetry for diffusion I/O.

Adapted from github.com/samuelyeung03/ssdiffuse (Copyright 2026 Samuel Man Hin Yeung,
Apache License 2.0) for InferSSD with Python 3.9+ compatibility, native OS read-ring
policy grounded in machine storage profiles (machine/probes.py), and host/device
staging memory budget controls.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional, Union

from inferssd.machine.characteristics import Storage
from inferssd.machine.characteristics import validate as validate_characteristics
from inferssd.strategy.inputs import model_drive_key

# POSIX/Linux O_DIRECT and Apple/Windows direct-I/O page alignment boundary.
ALIGNMENT = 4096
MIB = 1 << 20

# Measured fallback request size and queue depth used only when no per-drive Storage
# profile is supplied. Across InferSSD's frozen machine profiles (linux-x86-rtx5090,
# linux-arm-gb10, macos-m5, windows-x64-igpu), inferssd-ssdprobe's middle 4 MiB request
# size reaches its throughput knee at qd=4 on Linux x86/ARM and macOS (and qd=8 on
# Windows), while keeping macOS pool_ring thread creation (min(depth, max_readers=32))
# bounded to 4 reader threads. Pass a measured Storage profile for drive-specific knees.
DEFAULT_REQUEST_BYTES = 4 * MIB
DEFAULT_RING_DEPTH = 4

# "native" is the production path (libinferssd_io -> ssd::platform::open_direct +
# ssd::io::read_ring per ADR 0005). "python" is an explicit reference/test baseline only.
IOBackendName = Literal["native", "python"]
CourierMode = Literal["block", "tensor_pipeline"]


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def effective_alignment(alignment: int = ALIGNMENT) -> int:
    """Return active direct-I/O alignment, respecting the 4 KiB ABI floor and larger drives."""
    if type(alignment) is not int or alignment < 512 or not _is_power_of_two(alignment):
        raise ValueError("alignment must be a power of two of at least 512")
    return max(ALIGNMENT, alignment)


@dataclass(frozen=True)
class DirectIOConfig:
    """Configuration for direct-I/O file reading.

    Production reads use ``io_backend="native"`` (``libinferssd_io`` over InferSSD's
    OS read ring: ``io_uring`` on Linux, IoRing/overlapped on Windows, pool ring on
    macOS). Discovery or initialization failures surface directly rather than silently
    falling back to Python ``os.preadv``. Pass ``io_backend="python"`` only for explicit
    reference or unit-test baselines.
    """

    num_workers: int = 1
    chunk_bytes: Optional[int] = None
    ring_depth: Optional[int] = None
    alignment_bytes: int = ALIGNMENT
    strict_direct: bool = True
    io_backend: IOBackendName = "native"
    native_lib_path: Optional[str] = None

    def __post_init__(self) -> None:
        if type(self.num_workers) is not int or self.num_workers < 1:
            raise ValueError("num_workers must be a positive integer")
        if (
            type(self.alignment_bytes) is not int
            or self.alignment_bytes < 512
            or not _is_power_of_two(self.alignment_bytes)
        ):
            raise ValueError("alignment_bytes must be a power of two of at least 512")
        eff_align = max(ALIGNMENT, self.alignment_bytes)
        chunk = self.chunk_bytes
        if chunk is None:
            chunk = _align_up(DEFAULT_REQUEST_BYTES, eff_align)
            object.__setattr__(self, "chunk_bytes", chunk)
        if type(chunk) is not int or chunk <= 0 or chunk % eff_align:
            raise ValueError(f"chunk_bytes must be a positive multiple of {eff_align}")
        if self.ring_depth is not None and (
            type(self.ring_depth) is not int or self.ring_depth < 1
        ):
            raise ValueError("ring_depth must be a positive integer when set")
        if self.io_backend not in ("native", "python"):
            raise ValueError("io_backend must be native or python")
        if self.native_lib_path is not None and not self.native_lib_path:
            raise ValueError("native_lib_path must be a nonempty path when set")

    @property
    def effective_alignment_bytes(self) -> int:
        """Active alignment respecting both the 4 KiB ABI minimum and larger drive sectors."""
        return max(ALIGNMENT, self.alignment_bytes)

    @property
    def effective_ring_depth(self) -> int:
        """Ring submission depth used for native OS read-ring initialization."""
        if self.ring_depth is not None:
            return self.ring_depth
        return max(DEFAULT_RING_DEPTH, self.num_workers)


@dataclass(frozen=True)
class CourierConfig:
    """Configuration for pinned-ring staging and asynchronous H2D copies."""

    slot_bytes: int
    direct_io: DirectIOConfig = field(default_factory=DirectIOConfig)
    mode: CourierMode = "block"
    num_slots: int = 2
    preallocate_gpu_slots: bool = False
    device: str = "auto"
    background_thread: bool = True
    prefetch_depth: int = 1
    coalesce_reads: bool = True
    coalesce_max_bytes: Optional[int] = None
    memory_budget_bytes: Optional[int] = None
    host_reserve_bytes: int = 0
    device_reserve_bytes: int = 0
    unified_memory: Optional[bool] = None
    enforce_memory_budget: bool = True

    def __post_init__(self) -> None:
        if type(self.slot_bytes) is not int or self.slot_bytes <= 0:
            raise ValueError("slot_bytes must be positive")
        if type(self.num_slots) is not int or self.num_slots < 2:
            raise ValueError("num_slots must be an integer of at least 2")
        if type(self.prefetch_depth) is not int or self.prefetch_depth < 1:
            raise ValueError("prefetch_depth must be a positive integer")
        # The active layer keeps its slot until the caller releases it.
        object.__setattr__(self, "num_slots", max(self.num_slots, self.prefetch_depth + 1))
        if self.mode not in ("block", "tensor_pipeline"):
            raise ValueError("mode must be block or tensor_pipeline")
        if self.device not in ("auto", "cpu", "cuda") and not self.device.startswith("cuda:"):
            raise ValueError("device must be auto, cpu, cuda, or cuda:<index>")
        align = self.direct_io.effective_alignment_bytes
        if self.coalesce_max_bytes is not None and (
            type(self.coalesce_max_bytes) is not int
            or self.coalesce_max_bytes <= 0
            or self.coalesce_max_bytes % align
        ):
            raise ValueError(
                f"coalesce_max_bytes must be a positive multiple of effective alignment ({align})"
            )
        if self.memory_budget_bytes is not None and (
            type(self.memory_budget_bytes) is not int or self.memory_budget_bytes <= 0
        ):
            raise ValueError("memory_budget_bytes must be a positive integer when set")
        if type(self.host_reserve_bytes) is not int or self.host_reserve_bytes < 0:
            raise ValueError("host_reserve_bytes must be a non-negative integer")
        if type(self.device_reserve_bytes) is not int or self.device_reserve_bytes < 0:
            raise ValueError("device_reserve_bytes must be a non-negative integer")

    @property
    def effective_coalesce_max_bytes(self) -> int:
        """Maximum coalesced span size: explicit value, else one bounded ring wave within a slot."""
        if self.coalesce_max_bytes is not None:
            return self.coalesce_max_bytes
        align = self.direct_io.effective_alignment_bytes
        chunk = self.direct_io.chunk_bytes
        assert chunk is not None
        slot_aligned = _align_up(self.slot_bytes, align)
        wave = chunk * self.direct_io.effective_ring_depth
        return min(slot_aligned, wave)


def select_storage_entry(
    storage_entries: Sequence[Storage],
    *,
    drive_key: Optional[str] = None,
    model_paths: Optional[Sequence[str]] = None,
) -> Storage:
    """Pick the measured Storage entry matching DRIVE_KEY or MODEL_PATHS.

    Follows strategy/derive.py's drive-matching contract: when a drive is named via
    DRIVE_KEY or resolved from MODEL_PATHS and no profile entry matches, raises
    ValueError rather than silently substituting another drive's measurements.
    """
    if not storage_entries:
        raise ValueError("machine profile contains no storage measurements")
    key = drive_key
    if key is None and model_paths is not None:
        key = model_drive_key(model_paths)
        if key is None:
            raise ValueError("the drive holding the model is not known")
    if key is not None:
        for entry in storage_entries:
            if entry["drive_key"] == key:
                return entry
        raise ValueError(f"no measurement of the drive {key}; run inferssd profile --model <model>")
    if len(storage_entries) == 1:
        return storage_entries[0]
    raise ValueError("machine profile contains multiple drives; specify drive_key or model_paths")


def load_storage_profile(
    path: Path,
    *,
    drive_key: Optional[str] = None,
    model_paths: Optional[Sequence[str]] = None,
) -> Storage:
    """Load and validate a machine characteristics JSON file and select its Storage entry."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    characteristics = validate_characteristics(raw)
    return select_storage_entry(
        characteristics["storage"],
        drive_key=drive_key,
        model_paths=model_paths,
    )


def derive_direct_io_config(
    storage: Optional[Storage] = None,
    *,
    workload_span_bytes: Optional[int] = None,
    strict_direct: bool = True,
    io_backend: IOBackendName = "native",
    native_lib_path: Optional[str] = None,
    num_workers: int = 1,
) -> DirectIOConfig:
    """Derive DirectIOConfig from a measured machine Storage profile and workload span size.

    Uses the drive's measured alignment_bytes, random_read throughput curve, per-request-size
    queue-depth knee (machine/probes.py), and backend qd_cap (e.g. macOS pool_ring::max_readers).
    When STORAGE is omitted, derives chunk and queue depth from WORKLOAD_SPAN_BYTES and the
    documented fallback request-size/queue-depth invariants.
    """
    if workload_span_bytes is not None and (
        type(workload_span_bytes) is not int or workload_span_bytes <= 0
    ):
        raise ValueError("workload_span_bytes must be a positive integer when set")

    if storage is None:
        align = ALIGNMENT
        chunk = DEFAULT_REQUEST_BYTES
        if workload_span_bytes is not None and workload_span_bytes < chunk:
            chunk = _align_up(workload_span_bytes, align)
        # Keep the documented conservative queue depth (DEFAULT_RING_DEPTH = 4) when
        # unprofiled, clamped down when a single smaller workload span needs fewer chunks.
        ring_depth = DEFAULT_RING_DEPTH
        if workload_span_bytes is not None:
            needed = max(1, math.ceil(workload_span_bytes / chunk))
            ring_depth = min(DEFAULT_RING_DEPTH, needed)
        return DirectIOConfig(
            num_workers=num_workers,
            chunk_bytes=chunk,
            ring_depth=ring_depth,
            alignment_bytes=align,
            strict_direct=strict_direct,
            io_backend=io_backend,
            native_lib_path=native_lib_path,
        )

    align = max(ALIGNMENT, int(storage["alignment_bytes"]))
    qd_cap = storage["qd_cap"]
    points: Mapping[tuple[int, int], float] = {
        (int(row["bytes"]), int(row["qd"])): float(row["Bps"]) for row in storage["random_read"]
    }
    knees = [(int(item["bytes"]), int(item["qd"])) for item in storage["knee"]]
    if not knees:
        raise ValueError("storage profile contains no knee points")

    candidates = knees
    if workload_span_bytes is not None:
        fitting = [pair for pair in knees if pair[0] <= workload_span_bytes]
        if fitting:
            candidates = fitting

    def score(pair: tuple[int, int]) -> tuple[float, int]:
        req_bytes, qd = pair
        effective_qd = min(qd, int(qd_cap)) if qd_cap is not None else qd
        bps = points.get((req_bytes, effective_qd))
        if bps is None:
            same_size = [
                rate
                for (size, depth), rate in points.items()
                if size == req_bytes and depth <= effective_qd
            ]
            bps = max(same_size, default=0.0)
        return (bps, req_bytes)

    chosen_bytes, chosen_qd = max(candidates, key=score)
    chunk = _align_up(chosen_bytes, align)
    ring_depth = min(chosen_qd, int(qd_cap)) if qd_cap is not None else chosen_qd
    ring_depth = max(1, ring_depth)
    return DirectIOConfig(
        num_workers=num_workers,
        chunk_bytes=chunk,
        ring_depth=ring_depth,
        alignment_bytes=align,
        strict_direct=strict_direct,
        io_backend=io_backend,
        native_lib_path=native_lib_path,
    )


def derive_courier_config(
    slot_bytes: int,
    storage: Optional[Storage] = None,
    *,
    mode: CourierMode = "block",
    num_slots: int = 2,
    preallocate_gpu_slots: bool = False,
    device: str = "auto",
    background_thread: bool = True,
    prefetch_depth: int = 1,
    coalesce_reads: bool = True,
    strict_direct: bool = True,
    io_backend: IOBackendName = "native",
    native_lib_path: Optional[str] = None,
    memory_budget_bytes: Optional[int] = None,
    host_reserve_bytes: int = 0,
    device_reserve_bytes: int = 0,
    unified_memory: Optional[bool] = None,
    enforce_memory_budget: bool = True,
) -> CourierConfig:
    """Derive a complete CourierConfig from slot geometry and an optional Storage profile."""
    direct_io = derive_direct_io_config(
        storage,
        workload_span_bytes=slot_bytes,
        strict_direct=strict_direct,
        io_backend=io_backend,
        native_lib_path=native_lib_path,
    )
    return CourierConfig(
        slot_bytes=slot_bytes,
        direct_io=direct_io,
        mode=mode,
        num_slots=num_slots,
        preallocate_gpu_slots=preallocate_gpu_slots,
        device=device,
        background_thread=background_thread,
        prefetch_depth=prefetch_depth,
        coalesce_reads=coalesce_reads,
        memory_budget_bytes=memory_budget_bytes,
        host_reserve_bytes=host_reserve_bytes,
        device_reserve_bytes=device_reserve_bytes,
        unified_memory=unified_memory,
        enforce_memory_budget=enforce_memory_budget,
    )


@dataclass(frozen=True)
class StagingBudget:
    """Accounted host and device staging bytes checked before Courier slot allocation."""

    host_staging_bytes: int
    device_staging_bytes: int
    host_budget_bytes: Optional[int]
    device_budget_bytes: Optional[int]
    unified_memory: bool = False


@dataclass(frozen=True)
class ReadStats:
    """Byte counters distinguishing direct, fallback, and padded syscall reads."""

    logical_bytes: int = 0
    direct_bytes: int = 0
    fallback_bytes: int = 0
    syscall_bytes: int = 0

    def __add__(self, other: ReadStats) -> ReadStats:
        return ReadStats(
            self.logical_bytes + other.logical_bytes,
            self.direct_bytes + other.direct_bytes,
            self.fallback_bytes + other.fallback_bytes,
            self.syscall_bytes + other.syscall_bytes,
        )


@dataclass(frozen=True)
class TelemetrySummary(ReadStats):
    """Per-layer I/O counters and transfer timings."""

    layer: Union[str, int] = ""
    slot: int = 0
    direct_read_s: float = 0.0
    h2d_issue_s: float = 0.0
    h2d_gpu_ms: Optional[float] = None
    alloc_wait_s: float = 0.0
    slot_sync_s: float = 0.0
