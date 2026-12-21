"""Benchmark BF16 DiT block weights under an 11 GiB RAM cap.

Adapted from ssdiffuse (https://github.com/samuelyeung03/ssdiffuse),
Copyright 2026 Samuel Man Hin Yeung, licensed under Apache-2.0.
Modified for InferSSD integration (inferssd.diffusion Courier & native
io_uring read_ring backends, synthetic benchmark geometries, and Python 3.9+
compatibility).
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import time
import traceback
from contextlib import ExitStack
from hashlib import sha256
from importlib import metadata
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

from inferssd.diffusion.telemetry import RTX_5090D_REFERENCE_PFLOP
from scripts.bench.diffusion import cgroup_telemetry as telemetry
from scripts.bench.diffusion.workload import (
    GEOMETRIES,
    H3_CHECKPOINT_BYTES,
    TINY,
    Checkpoint,
    Geometry,
    write_synthetic_checkpoint,
)

BACKENDS = (
    "diffusers_disk",
    "diffusers_cpu",
    "diffsynth_disk",
    "lightx2v_disk",
    "mmgp",
    "pagecache_mmap",
    "ssd_direct_ours",
    "ssd_direct_native",
    "ssd_direct_staged",
)
DIRECT_BACKENDS = ("ssd_direct_ours", "ssd_direct_native", "ssd_direct_staged")
FULL_STEPS = 49
FULL_LOOP_PFLOP = RTX_5090D_REFERENCE_PFLOP
WORKLOAD = "h3_shark_geometry_bf16_blocks"


def implementation(package: str) -> str:
    try:
        version = metadata.version(package)
    except metadata.PackageNotFoundError as error:
        raise ImportError(
            f"{package} requires an installed Python distribution with version metadata"
        ) from error
    return f"upstream_library:{package}=={version}"


def resolve_checkpoint_source(
    args: argparse.Namespace,
    env: Optional[Dict[str, str]] = None,
) -> Optional[Path]:
    """Resolve the single checkpoint source across CLI flags and SSDIFFUSE_CHECKPOINT.

    Precedence:
    - Explicit ``--checkpoint`` and ``--synthetic-blocks`` together are rejected.
    - ``--dry-run`` or ``--synthetic-blocks`` always selects a synthetic workload (returning
      ``None``) and ignores ``SSDIFFUSE_CHECKPOINT`` so metadata and loaded weights always agree.
    - Otherwise uses explicit ``--checkpoint``, falling back to ``SSDIFFUSE_CHECKPOINT``.
    """
    if args.checkpoint is not None and args.synthetic_blocks is not None:
        raise ValueError("--checkpoint and --synthetic-blocks are mutually exclusive")
    if args.dry_run or args.synthetic_blocks is not None:
        return None
    if args.checkpoint is not None:
        return args.checkpoint
    source = os.environ if env is None else env
    env_path = source.get("SSDIFFUSE_CHECKPOINT")
    return Path(env_path) if env_path else None


def resolve_geometry(args: argparse.Namespace) -> Tuple[str, Geometry, bool]:
    if args.dry_run:
        name = args.geometry or "tiny"
        geom = GEOMETRIES[name]
        if args.synthetic_blocks is not None:
            geom = geom.with_blocks(args.synthetic_blocks)
        return name, geom, True
    if args.synthetic_blocks is not None:
        name = args.geometry or "medium"
        return name, GEOMETRIES[name].with_blocks(args.synthetic_blocks), True
    name = args.geometry or "h3"
    return name, GEOMETRIES[name], False


def seed_result(args: argparse.Namespace) -> Dict[str, Any]:
    geom_name, geometry, is_synthetic = resolve_geometry(args)
    if args.dry_run:
        workload = "tiny_bf16_cpu_smoke" if geometry == TINY else f"{geom_name}_bf16_cpu_smoke"
    elif is_synthetic:
        workload = f"synthetic_{geom_name}_{geometry.blocks}b_bf16_blocks"
    elif geom_name == "h3":
        workload = WORKLOAD
    else:
        workload = f"{geom_name}_geometry_bf16_blocks"
    return {
        "schema_version": 1,
        "backend": args.backend,
        "implementation": "faithful_protocol_replica",
        "implementation_applied": False,
        "scope": "full_49_step" if args.steps == FULL_STEPS else "steady_5_step_projected",
        "synthetic": is_synthetic,
        "workload": workload,
        "input_source": "seeded_synthetic_block_activations_and_conditioning",
        "geometry": geometry.describe(),
        "seed": args.seed,
        "steps_requested": args.steps,
        "prefetch_depth": args.prefetch_depth,
        "sdpa_backend": args.sdpa_backend,
        "io_backend": "native" if args.backend == "ssd_direct_native" else args.io_backend,
        "steps_completed": 0,
        "checkpoint_reference_payload_bytes": H3_CHECKPOINT_BYTES,
        "timing": {
            "steps": [],
            "loop_wall_s": None,
            "steady_step_s": None,
            "projected_49_step_s": None,
        },
        "reference_49_step_pflop": (
            None if (args.dry_run or is_synthetic or geom_name != "h3") else FULL_LOOP_PFLOP
        ),
        "result_kind": "dry_run" if args.dry_run else "benchmark",
    }


def time_steps(
    forward: Callable[[], Any],
    result: Dict[str, Any],
    save: Callable[[], None],
    steps: int,
    torch: Any,
    *,
    cuda: bool,
) -> None:
    timings = result["timing"]
    if cuda:
        # Create and initialize events before the start of the cold workload.
        start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        start.record()
        end.record()
        end.synchronize()

    timings["loop_start_monotonic_s"] = time.monotonic()
    output = None
    for index in range(steps):
        step_start = time.monotonic()
        if cuda:
            start.record()
        output = forward()
        if cuda:
            end.record()
            end.synchronize()
        step_end = time.monotonic()
        timings["steps"].append(
            {
                "index": index,
                "wall_s": step_end - step_start,
                "start_monotonic_s": step_start,
                "end_monotonic_s": step_end,
                "cuda_event_s": start.elapsed_time(end) / 1000 if cuda else None,
            }
        )
        result["steps_completed"] = index + 1
        # Preserve already completed steps if a later step is terminated. These writes
        # are outside the step brackets and inside the loop wall clock.
        save()
    timings["loop_end_monotonic_s"] = time.monotonic()
    timings["loop_wall_s"] = timings["loop_end_monotonic_s"] - timings["loop_start_monotonic_s"]
    timings["loop_cuda_event_s"] = (
        sum(row["cuda_event_s"] for row in timings["steps"]) if cuda else None
    )
    timings["cold_step_s"] = timings["steps"][0]["wall_s"]
    steady = [row["wall_s"] for row in timings["steps"][1:]]
    if steady:
        timings["steady_step_count"] = len(steady)
        timings["steady_step_s"] = statistics.mean(steady)
        if cuda and steps < FULL_STEPS:
            timings["projected_49_step_s"] = (
                timings["cold_step_s"] + (FULL_STEPS - 1) * timings["steady_step_s"]
            )
    if cuda and steady:
        timings["steady_cuda_event_s"] = statistics.mean(
            row["cuda_event_s"] for row in timings["steps"][1:]
        )
    if output is None or not torch.isfinite(output).all().item():
        raise FloatingPointError("final block output contains nonfinite values")
    result["output_prefix_f32"] = output[0, :8].float().cpu().tolist()


def dry_run(args: argparse.Namespace, result: Dict[str, Any], save: Callable[[], None]) -> None:
    result.update(status="dry_run", limits_verified=False, dry_run_execution="schema_only")
    try:
        import torch
    except ImportError:
        save()
        return
    from scripts.bench.diffusion.dit import Stack, inputs

    _name, geometry, _is_syn = resolve_geometry(args)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    with torch.inference_mode():
        model = Stack(geometry, "cpu").eval()
        arguments = inputs(geometry, "cpu", args.seed)
        time_steps(lambda: model(*arguments), result, save, args.steps, torch, cuda=False)
    result["dry_run_execution"] = "tiny_bf16_cpu_forward"


def setup_backend(
    args: argparse.Namespace,
    result: Dict[str, Any],
    save: Callable[[], None],
    resources: ExitStack,
    model: Any,
    checkpoint: Checkpoint,
    arguments: Tuple[Any, ...],
    geometry: Geometry,
) -> Tuple[Callable[[], Any], Callable[[], Dict[str, Any]]]:
    from scripts.bench.diffusion import backends

    if args.backend in ("ssd_direct_ours", "ssd_direct_native"):
        effective_io = "native" if args.backend == "ssd_direct_native" else args.io_backend
        native_lib = str(args.native_lib) if args.native_lib is not None else None
        slots = max(2, args.prefetch_depth + 1)
        storage = None
        if getattr(args, "profile", None) is not None:
            from inferssd.diffusion import load_storage_profile

            storage = load_storage_profile(
                args.profile,
                model_paths=[str(shard) for shard in checkpoint.shards],
            )
        loader = backends.CourierLoader(
            checkpoint,
            args.workers,
            resources,
            prefetch_depth=args.prefetch_depth,
            io_backend=effective_io,
            native_lib_path=native_lib,
            device="cuda:0",
            coalesce_reads=True,
            storage=storage,
            memory_budget_bytes=args.memory_limit_gib * 2**30,
        )
        result.update(
            implementation="inferssd.diffusion:Courier",
            implementation_applied=True,
            backend_options={
                "workers": args.workers,
                "pinned_host_slots": slots,
                "gpu_weight_slots": slots,
                "loader": "inferssd_diffusion_courier",
                "io_backend_requested": effective_io,
                "io_backend_active": loader.active_io_backend(),
                "native_lib": native_lib,
                "coalesce_reads": True,
            },
        )
        save()
        return lambda: loader.forward(model, arguments), loader.describe

    if args.backend.startswith("diffusers_"):
        impl = implementation("diffusers")
        from diffusers.hooks import apply_group_offloading

        disk_path = None
        if args.backend == "diffusers_disk":
            disk_path = (
                args.offload_to_disk_path or (args.output_dir / "diffusers_weights")
            ).resolve()
            disk_path.mkdir(parents=True, exist_ok=False)
            available = os.statvfs(disk_path)
            if available.f_bavail * available.f_frsize < geometry.blocks * geometry.block_bytes:
                raise OSError(
                    f"insufficient free disk space for Diffusers group files: {disk_path}"
                )
        backends.map_model(model, checkpoint)
        result.update(
            implementation=impl,
            implementation_applied=True,
            backend_options={
                "offload_type": "block_level",
                "num_blocks_per_group": 1,
                "use_stream": True,
                "record_stream": True,
                "low_cpu_mem_usage": False,
                "offload_to_disk_path": str(disk_path) if disk_path is not None else None,
            },
        )
        save()
        # ModelMixin.enable_group_offload delegates to this public function.
        apply_group_offloading(
            model,
            onload_device="cuda:0",
            offload_device="cpu",
            offload_type="block_level",
            num_blocks_per_group=1,
            use_stream=True,
            record_stream=True,
            low_cpu_mem_usage=False,
            offload_to_disk_path=str(disk_path) if disk_path is not None else None,
        )
        return lambda: model(*arguments), lambda: {}

    if args.backend == "mmgp":
        impl = implementation("mmgp")
        from mmgp import offload

        backends.map_model(model, checkpoint)
        result.update(
            implementation=impl,
            implementation_applied=True,
            backend_options={"profile": args.mmgp_profile, "quantizeTransformer": False},
        )
        save()
        manager = offload.profile(
            {"transformer": model}, profile_no=args.mmgp_profile, quantizeTransformer=False
        )
        if callable(getattr(manager, "release", None)):
            resources.callback(manager.release)
        return lambda: model(*arguments), lambda: {}

    if args.backend == "diffsynth_disk":
        try:
            impl = implementation("diffsynth")
            from diffsynth.core.vram.disk_map import DiskMap
        except ImportError as error:
            result.update(
                backend_options={
                    "loader": "safetensors.safe_open",
                    "upstream_unavailable": str(error),
                }
            )
            tensor = resources.enter_context(backends.safe_opener(checkpoint))
        else:
            result.update(
                implementation=impl,
                implementation_applied=True,
                backend_options={"loader": "diffsynth.DiskMap", "target": "cpu"},
            )
            save()
            disk_map = DiskMap([str(path) for path in checkpoint.shards], device="cpu")
            if callable(getattr(disk_map, "close", None)):
                resources.callback(disk_map.close)

            def tensor(entry: Any) -> Any:
                return disk_map[entry.key]

        result["implementation_applied"] = True
        save()
        return lambda: backends.on_demand(model, checkpoint, tensor, arguments), lambda: {}

    light_manager = None
    light_fallback = None
    if args.backend == "lightx2v_disk":
        try:
            light_impl = implementation("lightx2v")
            from lightx2v_platform.base import global_var

            if global_var.AI_DEVICE not in (None, "cuda"):
                raise ImportError(f"LightX2V was already configured for {global_var.AI_DEVICE}")
            global_var.AI_DEVICE = global_var.PLATFORM = "cuda"
            from lightx2v.common.offload.manager import WeightAsyncStreamManager
        except (ImportError, AttributeError, TypeError) as error:
            light_fallback = str(error)
        else:
            light_manager = WeightAsyncStreamManager("block")
            result["implementation"] = light_impl

    slots = args.prefetch_depth + 1
    result.update(
        implementation_applied=True,
        backend_options={
            "workers": args.workers,
            "pinned_host_slots": slots,
            "gpu_weight_slots": slots,
            "loader": {
                "pagecache_mmap": "buffered_mmap",
                "lightx2v_disk": "safetensors_lazy_safe_open",
                "ssd_direct_staged": "aligned_preadv_o_direct",
            }[args.backend],
        },
    )
    if light_fallback:
        result["backend_options"]["upstream_unavailable"] = light_fallback
    save()
    loader = backends.StagedLoader(
        checkpoint, args.backend, args.workers, resources, prefetch_depth=args.prefetch_depth
    )
    if light_manager is not None:
        light_manager.init_cpu_buffer(
            [backends.LightCPUBuffer(loader, slot) for slot in loader.slots]
        )
        light_manager.init_cuda_buffer(
            [backends.LightCudaBuffer(slot.device) for slot in loader.slots]
        )
        light_manager.init_lazy_load(num_workers=args.workers)
        resources.callback(light_manager.executor.shutdown, wait=True)
        return lambda: backends.lightx2v_forward(light_manager, model, arguments), loader.describe
    return lambda: loader.forward(model, arguments), loader.describe


def process_io() -> Dict[str, int]:
    content = telemetry.read_text(Path("/proc/self/io")) or ""
    return {
        key: int(value)
        for key, value in (line.split(":") for line in content.splitlines() if ":" in line)
    }


def _apply_unscoped_gpu_selector(gpu: str) -> None:
    """Apply --gpu via CUDA_VISIBLE_DEVICES before CUDA initialization for --no-cgroup runs."""
    target = str(gpu)
    if "torch" in sys.modules:
        loaded_torch = sys.modules["torch"]
        cuda_mod = getattr(loaded_torch, "cuda", None)
        if (
            cuda_mod is not None
            and callable(getattr(cuda_mod, "is_initialized", None))
            and cuda_mod.is_initialized()
            and os.environ.get("CUDA_VISIBLE_DEVICES") != target
        ):
            raise RuntimeError(
                "cannot apply --gpu in --no-cgroup mode after CUDA initialization"
            )
    os.environ["CUDA_VISIBLE_DEVICES"] = target


def benchmark(args: argparse.Namespace, result: Dict[str, Any], save: Callable[[], None]) -> None:
    if not args.no_cgroup:
        group = telemetry.pid_cgroup()
        if str(group) != os.environ.get(telemetry.SCOPE_ENV):
            raise RuntimeError("benchmark process left its verified telemetry scope")
        limit_bytes = int(
            os.environ.get(telemetry.LIMIT_ENV, str(args.memory_limit_gib * 2**30))
        )
        telemetry.verify_limits(group, telemetry.cgroup_snapshot(group), limit_bytes=limit_bytes)
    else:
        result["limits_verified"] = False
        result["gpu_selector"] = str(args.gpu)
        _apply_unscoped_gpu_selector(args.gpu)

    import torch

    from scripts.bench.diffusion.backends import attention_kernel
    from scripts.bench.diffusion.dit import Stack, inputs

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("a CUDA GPU with native BF16 support is required")
    torch.set_num_threads(1)
    geom_name, geometry, is_synthetic = resolve_geometry(args)
    attention = "cudnn_flash_efficient" if args.sdpa_backend == "auto" else args.sdpa_backend
    result.update(
        {
            "torch_version": str(torch.__version__),
            "cuda_version": torch.version.cuda,
            "device_name": torch.cuda.get_device_name(0),
            "device_sm_count": torch.cuda.get_device_properties(0).multi_processor_count,
            "attention": f"torch_sdpa_{attention}_per_packed_span",
        }
    )
    result["harness_sha256"] = {
        path.name: sha256(path.read_bytes()).hexdigest()
        for path in sorted(Path(__file__).parent.glob("*.py"))
    }
    if is_synthetic:
        syn_dir = args.output_dir / "synthetic_checkpoint"
        checkpoint = write_synthetic_checkpoint(syn_dir, geometry, seed=args.seed)
    else:
        if args.checkpoint is None:
            raise ValueError("checkpoint path is required for non-synthetic benchmarks")
        require_original = geom_name == "h3"
        checkpoint = Checkpoint(args.checkpoint, geometry, require_original=require_original)
    result["checkpoint"] = checkpoint.describe()
    setup_started = time.monotonic()
    with torch.inference_mode(), attention_kernel(args.sdpa_backend), ExitStack() as resources:
        model = Stack(geometry).eval()
        arguments = inputs(geometry, "cuda:0", args.seed)
        forward, backend_receipt = setup_backend(
            args, result, save, resources, model, checkpoint, arguments, geometry
        )
        torch.cuda.synchronize()
        result["setup_s"] = time.monotonic() - setup_started
        result["vram_before_loop_allocated_bytes"] = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        before_io = process_io()
        time_steps(forward, result, save, args.steps, torch, cuda=True)
        result["process_io_loop_delta"] = {
            key: value - before_io[key]
            for key, value in process_io().items()
            if key in before_io
        }
        result.update(
            peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_torch_reserved_bytes=torch.cuda.max_memory_reserved(),
            backend_receipt=backend_receipt(),
        )


def run_driver(args: argparse.Namespace, result: Dict[str, Any], path: Path) -> int:
    def save() -> None:
        telemetry.write_json(path, result)

    result["status"] = "running"
    save()
    try:
        if args.dry_run:
            dry_run(args, result, save)
        else:
            benchmark(args, result, save)
            result["status"] = "pass"
    except Exception as error:
        result["status"] = (
            "unavailable"
            if isinstance(error, ImportError)
            else "cuda_oom"
            if type(error).__name__ == "OutOfMemoryError"
            else "failed"
        )
        result["error"] = f"{type(error).__name__}: {error}"
        traceback.print_exc()
        return 1
    finally:
        save()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True, choices=BACKENDS)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="BF16 safetensors transformer directory (falls back to SSDIFFUSE_CHECKPOINT when --synthetic-blocks is not set)",
    )
    parser.add_argument(
        "--geometry",
        choices=tuple(GEOMETRIES.keys()),
        default=None,
        help="DiT geometry preset: tiny, medium, or h3 (default: tiny for dry-run, medium for synthetic, h3 otherwise)",
    )
    parser.add_argument(
        "--synthetic-blocks",
        type=int,
        default=None,
        help="generate a deterministic synthetic BF16 checkpoint with N blocks for real CUDA runs without external weights",
    )
    parser.add_argument(
        "--io-backend",
        choices=("native", "python"),
        default="native",
        help="I/O backend for ssd_direct_ours (native OS ring default; python is explicit reference baseline)",
    )
    parser.add_argument(
        "--profile",
        type=Path,
        default=None,
        help="optional machine profile JSON from `inferssd profile` to ground I/O chunk size and ring depth",
    )
    parser.add_argument(
        "--native-lib",
        type=Path,
        default=None,
        help="explicit path to libinferssd_io shared library",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--offload-to-disk-path", type=Path, help="fresh Diffusers group-file directory"
    )
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20261031)
    parser.add_argument(
        "--workers",
        type=int,
        help="I/O worker count 1..8 (SSD Direct defaults to 1; LightX2V defaults to 4)",
    )
    parser.add_argument(
        "--prefetch-depth",
        type=int,
        default=1,
        help="blocks to stage ahead of compute (direct backends support depths above 1)",
    )
    parser.add_argument(
        "--sdpa-backend",
        choices=("auto", "cudnn", "flash", "efficient"),
        default="auto",
        help="fused SDPA backend for CUDA runs (default: auto)",
    )
    parser.add_argument("--mmgp-profile", type=int, choices=(4, 5), default=5)
    parser.add_argument("--gpu", default="0", help="physical NVIDIA GPU index or UUID")
    parser.add_argument(
        "--memory-limit-gib",
        type=int,
        default=11,
        help="cgroup v2 MemoryMax cap in GiB (default: 11)",
    )
    parser.add_argument("--allow-existing-scope", action="store_true")
    parser.add_argument("--no-cgroup", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    raw_argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(raw_argv)
    if args.memory_limit_gib < 1:
        parser.error("--memory-limit-gib must be a positive integer")
    if args.synthetic_blocks is not None and args.synthetic_blocks < 1:
        parser.error("--synthetic-blocks must be at least 1")
    try:
        args.checkpoint = resolve_checkpoint_source(args)
    except ValueError as error:
        parser.error(str(error))
    if not args.dry_run and args.checkpoint is None and args.synthetic_blocks is None:
        parser.error(
            "--checkpoint, SSDIFFUSE_CHECKPOINT, or --synthetic-blocks is required for a CUDA benchmark"
        )
    if not 2 <= args.steps <= FULL_STEPS:
        parser.error("--steps must be between 2 and 49 (one cold step and at least one steady step)")
    if args.prefetch_depth < 1:
        parser.error("--prefetch-depth must be a positive integer")
    if args.prefetch_depth > 1 and args.backend not in DIRECT_BACKENDS:
        parser.error("--prefetch-depth above 1 requires a direct SSD backend")
    if args.workers is not None:
        if args.backend not in (*DIRECT_BACKENDS, "lightx2v_disk"):
            parser.error("--workers applies only to direct SSD backends or lightx2v_disk")
        if args.workers < 1:
            parser.error("--workers must be a positive integer")
    else:
        args.workers = 4 if args.backend == "lightx2v_disk" else 1
    result = seed_result(args)

    inherited = (
        os.environ.get(telemetry.OUTPUT_ENV) if os.environ.get(telemetry.SCOPE_ENV) else None
    )
    if inherited:
        if args.output_dir and args.output_dir.resolve() != Path(inherited):
            parser.error("--output-dir differs from the telemetry wrapper output directory")
        args.output_dir = Path(inherited)
        return run_driver(args, result, args.output_dir / "driver_result.json")
    if args.output_dir is None:
        parser.error("--output-dir is required outside the telemetry wrapper")
    if args.dry_run or args.no_cgroup:
        output = args.output_dir.resolve()
        output.mkdir(parents=True, exist_ok=True)
        if any(output.iterdir()):
            parser.error(f"run output must be empty: {output}")
        args.output_dir = output
        if args.no_cgroup and not args.dry_run:
            _apply_unscoped_gpu_selector(args.gpu)
            result["gpu_selector"] = str(args.gpu)
        path = output / "result.json"
        code = run_driver(args, result, path)
        print(path)
        return code
    command = [sys.executable, "-m", "scripts.bench.diffusion.matched_block_bench", *raw_argv]
    return telemetry.run_scope(
        command,
        args.output_dir,
        args.gpu,
        seed=result,
        allow_existing_scope=args.allow_existing_scope,
        memory_limit_gib=args.memory_limit_gib,
    )


if __name__ == "__main__":
    raise SystemExit(main())
