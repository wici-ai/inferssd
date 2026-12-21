"""Summarize Stage 1 wall time, sampled SM clocks, BF16 MFU, and memory.

Adapted from ssdiffuse (https://github.com/samuelyeung03/ssdiffuse),
Copyright 2026 Samuel Man Hin Yeung, licensed under Apache-2.0.
Modified for InferSSD integration (package import paths and Python 3.9+ typing).
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional

from inferssd.diffusion.telemetry import (
    rtx_5090d_bf16_mfu,
    rtx_5090d_bf16_roofline_gflops,
)
from scripts.bench.diffusion.cgroup_telemetry import read_json, write_json
from scripts.bench.diffusion.matched_block_bench import FULL_LOOP_PFLOP, FULL_STEPS, WORKLOAD

RESIDENT_LOOP_S = (614.4, 629.8)
SM_COUNT = 170
BF16_FLOP_PER_SM_CYCLE = int(round(rtx_5090d_bf16_roofline_gflops(1.0) / SM_COUNT))


def number(value: Any) -> Optional[float]:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def gpu_samples(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def summarize_run(path: Path, root: Path) -> Dict[str, Any]:
    result = read_json(path)
    cgroup = read_json(path.with_name("cgroup_summary.json"))
    samples = gpu_samples(path.with_name("gpu_telemetry.csv"))
    timing = result.get("timing", {})
    steps = timing.get("steps", [])
    full = result.get("scope") == "full_49_step"
    # Projected rows use the observed steady-step clock window. Full rows
    # include the cold step. Exclude clock samples taken during setup or shutdown.
    clock_start = (
        steps[0 if full or len(steps) < 2 else 1].get("start_monotonic_s") if steps else None
    )
    clock_stop = steps[-1].get("end_monotonic_s") if steps else None
    clocks = []
    if clock_start is not None and clock_stop is not None:
        for sample in samples:
            stamp, clock = number(sample.get("monotonic_s")), number(sample.get("clocks.sm"))
            if (
                stamp is not None
                and clock is not None
                and clock > 0
                and clock_start <= stamp <= clock_stop
            ):
                clocks.append(clock)
    mean_clock = statistics.mean(clocks) if clocks else None
    median_clock = statistics.median(clocks) if clocks else None
    matching_sm_count = result.get("device_sm_count") == SM_COUNT
    peak_tflops = (
        rtx_5090d_bf16_roofline_gflops(mean_clock / 1000.0) / 1000.0
        if mean_clock and matching_sm_count
        else None
    )
    loop_s = number(timing.get("loop_wall_s"))
    projection_s = number(timing.get("projected_49_step_s"))
    comparison_s = loop_s if full else projection_s
    done = result.get("steps_completed", 0)
    status = result.get("status", "unknown")
    comparable = (
        status == "pass"
        and result.get("scope") in ("full_49_step", "steady_5_step_projected")
        and result.get("limits_verified") is True
        and cgroup.get("limits_verified", True) is True
        and not cgroup.get("after_scope_error")
        and result.get("implementation_applied") is True
        and result.get("synthetic") is False
        and result.get("workload") == WORKLOAD
        and isinstance(done, int)
        and done == result.get("steps_requested")
        and (done == FULL_STEPS if full else 2 <= done < FULL_STEPS)
        and comparison_s is not None
        and comparison_s > 0
    )
    sustained_tflops = FULL_LOOP_PFLOP * 1000 / comparison_s if comparable and comparison_s else None
    vram_values = [
        value
        for sample in samples
        for value in (number(sample.get("memory.used")),)
        if value is not None
    ]
    peak_vram = max(vram_values, default=None)
    return {
        "run": str(path.parent.relative_to(root)) or ".",
        "backend": result.get("backend"),
        "implementation": result.get("implementation"),
        "implementation_applied": result.get("implementation_applied"),
        "scope": result.get("scope"),
        "status": status,
        "limits_verified": result.get("limits_verified"),
        "steps_requested": result.get("steps_requested"),
        "steps_completed": done,
        "device_name": result.get("device_name"),
        "device_sm_count": result.get("device_sm_count"),
        "steady_step_count": timing.get("steady_step_count"),
        "loop_wall_s": loop_s,
        "loop_cuda_event_s": timing.get("loop_cuda_event_s"),
        "steady_step_s": timing.get("steady_step_s"),
        "steady_cuda_event_s": timing.get("steady_cuda_event_s"),
        "projected_49_step_s": projection_s,
        "comparison_49_step_s": comparison_s if comparable else None,
        "comparison_time_kind": ("measured" if full else "projected") if comparable else None,
        "sm_clock_sample_count": len(clocks),
        "sm_clock_mean_mhz": mean_clock,
        "sm_clock_median_mhz": median_clock,
        "operating_bf16_peak_tflops": peak_tflops,
        "sustained_tflops": sustained_tflops,
        "mfu_percent": (
            100.0
            * rtx_5090d_bf16_mfu(
                comparison_s, mean_clock / 1000.0, workload_pflop=FULL_LOOP_PFLOP
            )
            if comparable and comparison_s and mean_clock and matching_sm_count
            else None
        ),
        "slowdown_vs_resident_ratio": (
            [comparison_s / value for value in reversed(RESIDENT_LOOP_S)]
            if comparable and comparison_s
            else None
        ),
        "peak_vram_mib": peak_vram,
        "peak_cgroup_bytes": cgroup.get("peak_cgroup_bytes"),
        "peak_sampled_process_rss_bytes": cgroup.get("peak_sampled_process_rss_bytes"),
        "peak_torch_allocated_bytes": result.get("peak_torch_allocated_bytes"),
        "oom_kill_delta": cgroup.get("oom_kill_delta", result.get("oom_kill_delta")),
        "backend_options": result.get("backend_options"),
        "error": result.get("error"),
        "gpu_telemetry_error": cgroup.get("gpu_error"),
    }


def cell(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value).replace("|", r"\|").replace("\n", " ")


def markdown(rows: List[Dict[str, Any]]) -> str:
    text = [
        "# Stage 1 SSD prefetch baselines",
        "",
        "Projected runs use one measured cold step plus 48 times the measured steady mean. "
        "Full runs use measured 49-step wall time. MFU uses the mean observed SM clock and the "
        "136.384698 PFLOP workload model. Slowdown uses the reconstructed 614.4–629.8 s resident interval. "
        "GPU memory is sampled device-wide. Cgroup memory includes file cache.",
        "",
        "| Run | Backend | Implementation | Scope | Status | Steps | Loop wall (s) | Steady wall / CUDA (s) | "
        "49-step wall (s) | SM mean / median (MHz) | BF16 peak (TFLOP/s) | Sustained (TFLOP/s) | MFU (%) | "
        "Slowdown (×) | Peak VRAM (MiB) | Peak cgroup memory (GiB) | OOM kills |",
        "| " + " | ".join(["---"] * 17) + " |",
    ]
    for row in rows:
        slowdown = row["slowdown_vs_resident_ratio"]
        group = row["peak_cgroup_bytes"]
        time_49 = row["comparison_49_step_s"]
        cells = [
            row["run"],
            row["backend"],
            row["implementation"],
            row["scope"],
            row["status"],
            f"{row['steps_completed']}/{cell(row['steps_requested'])}",
            row["loop_wall_s"],
            f"{cell(row['steady_step_s'])} / {cell(row['steady_cuda_event_s'])}",
            f"{cell(time_49)} ({row['comparison_time_kind']})" if time_49 is not None else None,
            f"{cell(row['sm_clock_mean_mhz'])} / {cell(row['sm_clock_median_mhz'])}",
            row["operating_bf16_peak_tflops"],
            row["sustained_tflops"],
            row["mfu_percent"],
            f"{slowdown[0]:.3f}–{slowdown[1]:.3f}" if slowdown is not None else None,
            row["peak_vram_mib"],
            group / 2**30 if group is not None else None,
            row["oom_kill_delta"],
        ]
        text.append("| " + " | ".join(map(cell, cells)) + " |")
    return "\n".join(text) + "\n"


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path)
    args = parser.parse_args(argv)
    root = args.results_dir.resolve()
    if not root.is_dir():
        parser.error(f"results directory does not exist: {root}")
    rows = [summarize_run(path, root) for path in sorted(root.rglob("result.json"))]
    write_json(
        root / "stage1_summary.json",
        {
            "schema_version": 1,
            "flop_model_49_step_pflop": FULL_LOOP_PFLOP,
            "resident_reconstructed_s": RESIDENT_LOOP_S,
            "sm_count": SM_COUNT,
            "bf16_flop_per_sm_cycle": BF16_FLOP_PER_SM_CYCLE,
            "runs": rows,
        },
    )
    (root / "stage1_table.md").write_text(markdown(rows))


if __name__ == "__main__":
    main()
