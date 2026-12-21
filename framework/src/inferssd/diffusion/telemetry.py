"""Read NVIDIA GPU telemetry and calculate a dense BF16 roofline.

Adapted from github.com/samuelyeung03/ssdiffuse (Copyright 2026 Samuel Man Hin Yeung,
Apache License 2.0) for InferSSD with Python 3.9+ compatibility.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from time import time
from typing import Optional, Union

from inferssd.platform.captured_command import run_captured

RTX_5090D_REFERENCE_PFLOP = 136.384698
SW_POWER_CAP = 0x4
HW_THERMAL_SLOWDOWN = 0x40

_FIELDS = (
    "index",
    "clocks.sm",
    "clocks.mem",
    "power.draw",
    "temperature.gpu",
    "utilization.gpu",
    "memory.used",
    "clocks_event_reasons.active",
)


@dataclass(frozen=True)
class GPUSample:
    """One timestamped GPU telemetry snapshot."""

    timestamp_s: Optional[float]
    gpu_index: Optional[int]
    sm_clock_mhz: Optional[int]
    mem_clock_mhz: Optional[int]
    power_w: Optional[float]
    temperature_c: Optional[int]
    utilization_pct: Optional[int]
    memory_used_mib: Optional[int]
    clocks_event_reasons_active: Optional[int]
    clocks_event_reasons_raw: Optional[str] = None

    @property
    def sw_power_cap(self) -> Optional[bool]:
        mask = self.clocks_event_reasons_active
        return None if mask is None else bool(mask & SW_POWER_CAP)

    @property
    def hw_thermal_slowdown(self) -> Optional[bool]:
        mask = self.clocks_event_reasons_active
        return None if mask is None else bool(mask & HW_THERMAL_SLOWDOWN)


def _value(cell: str) -> Optional[str]:
    cell = cell.strip()
    if (
        not cell
        or cell.casefold() in {"n/a", "not supported", "unknown error"}
        or cell.startswith("[")
    ):
        return None
    return cell.split(maxsplit=1)[0]


def parse_nvidia_smi_csv(csv_text: str, *, timestamp_s: Optional[float] = None) -> list[GPUSample]:
    """Parse nvidia-smi query rows in field order, with optional index, header and units."""
    samples: list[GPUSample] = []
    for row in csv.reader(csv_text.splitlines(), skipinitialspace=True):
        if not row or not any(cell.strip() for cell in row):
            continue
        if not samples and row[0].strip().split(" ", 1)[0] in {
            "index",
            "clocks.sm",
            "clocks.current.sm",
        }:
            continue
        if len(row) == len(_FIELDS) - 1:
            row = ["", *row]
        elif len(row) > len(_FIELDS):
            # Preserve comma-separated multi-value throttle/event masks in the trailing field.
            tail = ",".join(part.strip() for part in row[len(_FIELDS) - 1 :])
            row = [*row[: len(_FIELDS) - 1], tail]
        if len(row) != len(_FIELDS):
            raise ValueError(
                f"expected seven GPU fields and an optional index, got {len(row)} columns"
            )
        index, sm, mem, power, temp, util, used = map(_value, row[:7])
        raw_mask_cell = row[7].strip()
        mask_parts = [_value(part) for part in raw_mask_cell.split(",")]
        parsed_parts = [
            int(part, 16 if part.lower().startswith("0x") else 10)
            for part in mask_parts
            if part is not None
        ]
        combined_mask: Optional[int] = None
        for bits in parsed_parts:
            combined_mask = bits if combined_mask is None else (combined_mask | bits)
        raw_mask = ",".join(part for part in mask_parts if part is not None) or None
        samples.append(
            GPUSample(
                timestamp_s=timestamp_s,
                gpu_index=None if index is None else int(index),
                sm_clock_mhz=None if sm is None else int(sm),
                mem_clock_mhz=None if mem is None else int(mem),
                power_w=None if power is None else float(power),
                temperature_c=None if temp is None else int(temp),
                utilization_pct=None if util is None else int(util),
                memory_used_mib=None if used is None else int(used),
                clocks_event_reasons_active=combined_mask,
                clocks_event_reasons_raw=raw_mask,
            )
        )
    return samples


@dataclass(frozen=True)
class NvidiaSMISampler:
    """Collect timestamped snapshots by calling sample() at the desired cadence."""

    gpu: Optional[Union[str, int]] = None
    executable: str = "nvidia-smi"
    timeout_s: float = 5.0

    def sample(self) -> list[GPUSample]:
        command = [self.executable, "--format=csv,noheader,nounits"]
        if self.gpu is not None:
            command.extend(("--id", str(self.gpu)))
        query = "--query-gpu=" + ",".join(_FIELDS)
        result = run_captured([*command, query], timeout=self.timeout_s)
        if result.returncode and "clocks_event_reasons.active" in (result.stdout + result.stderr):
            legacy = query.replace("clocks_event_reasons.active", "clocks_throttle_reasons.active")
            result = run_captured([*command, legacy], timeout=self.timeout_s)
        result.check_returncode()
        return parse_nvidia_smi_csv(result.stdout, timestamp_s=time())


def rtx_5090d_bf16_roofline_gflops(sm_clock_ghz: float) -> float:
    """Dense BF16 peak in GFLOP/s at the supplied RTX 5090 D SM clock."""
    if not math.isfinite(sm_clock_ghz) or sm_clock_ghz <= 0:
        raise ValueError("SM clock must be positive and finite")
    return 170 * 512 * sm_clock_ghz


def rtx_5090d_bf16_mfu(
    elapsed_s: float,
    sm_clock_ghz: float,
    *,
    workload_pflop: float = RTX_5090D_REFERENCE_PFLOP,
) -> float:
    """Return the modeled utilization fraction for a workload measured in PFLOP."""
    if not math.isfinite(elapsed_s) or elapsed_s <= 0:
        raise ValueError("elapsed time must be positive and finite")
    if not math.isfinite(workload_pflop) or workload_pflop < 0:
        raise ValueError("workload PFLOP must be nonnegative and finite")
    peak_gflops = rtx_5090d_bf16_roofline_gflops(sm_clock_ghz)
    return (workload_pflop * 1e6 / elapsed_s) / peak_gflops
