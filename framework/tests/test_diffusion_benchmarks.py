"""CPU and CLI checks for the diffusion benchmark harness and inferssd diffusion commands.

Adapted from ssdiffuse (https://github.com/samuelyeung03/ssdiffuse),
Copyright 2026 Samuel Man Hin Yeung, licensed under Apache-2.0.
Modified for InferSSD integration (scripts.bench.diffusion harness, CourierLoader,
synthetic BF16 checkpoints, and inferssd diffusion CLI subcommands).
"""

from __future__ import annotations

import csv
import errno
import json
import mmap
import os
import struct
import subprocess
import sys
from contextlib import ExitStack, nullcontext
from math import prod
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.bench.diffusion import cgroup_telemetry as telemetry  # noqa: E402
from scripts.bench.diffusion import matched_block_bench as driver  # noqa: E402
from scripts.bench.diffusion import summarize_stage1 as summary  # noqa: E402
from scripts.bench.diffusion.workload import (  # noqa: E402
    H3,
    MEDIUM,
    TINY,
    Checkpoint,
    TensorSlice,
    write_synthetic_checkpoint,
)

from inferssd.cli import main as cli_main  # noqa: E402


def _subprocess_env() -> dict[str, str]:
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{existing}" if existing else str(REPO_ROOT)
    return env


def test_gpu_csv_and_linux_memory_parsing(tmp_path):
    gpu = telemetry.parse_gpu_csv(
        "2026/12/08 19:33:52.022, 7118, 93, 67, 362.3, 2280, 14001, 0x10, 0x02\n"
        "2026/12/08 19:33:53.022, 7118, 93, 67, N/A, 2310, 14001, 0x0\n"
    )
    assert gpu[0]["clocks.sm"] == "2280"
    assert gpu[0]["clocks_event_reasons.active"] == "0x10,0x02"
    assert gpu[1]["power.draw"] == "N/A"
    assert telemetry.parse_proc_status("Name:\tpython\nVmHWM:\t1048 kB\nVmRSS:\t998 kB\n") == {
        "vm_hwm_bytes": 1048 * 1024,
        "vm_rss_bytes": 998 * 1024,
    }
    assert (
        telemetry.parse_cgroup_path("4:cpu:/legacy\n0::/user.slice/stage1.scope\n")
        == "/user.slice/stage1.scope"
    )
    with pytest.raises(ValueError, match="unified"):
        telemetry.parse_cgroup_path("4:cpu:/legacy")
    parent = tmp_path / "user.slice"
    group = parent / "stage1.scope"
    group.mkdir(parents=True)
    (parent / "memory.max").write_text("max\n")
    (parent / "memory.swap.max").write_text("max\n")
    (parent / "memory.events").write_text("oom 0\noom_kill 0\n")
    (group / "memory.events").write_text("high 0\nmax 3\noom 2\noom_kill 1\n")
    (group / "memory.max").write_text(f"{11 * 2**30}\n")
    (group / "memory.swap.max").write_text("0\n")
    (group / "memory.peak").write_text("12345678\n")
    (group / "memory.current").write_text("11223456\n")
    receipt = telemetry.cgroup_snapshot(group)
    assert receipt["memory.events"]["oom_kill"] == 1
    assert receipt["memory.peak"] == 12345678
    verified = telemetry.verify_limits(group, receipt, root=tmp_path)
    assert verified["scope"] == str(group)

    # Missing memory.peak must fail verification.
    receipt_no_peak = {k: v for k, v in receipt.items() if k != "memory.peak"}
    with pytest.raises(RuntimeError, match="memory.peak"):
        telemetry.verify_limits(group, receipt_no_peak, root=tmp_path)

    # Missing ancestor OOM counters must fail verification via shared platform.resources contract.
    (parent / "memory.events").write_text("low 0\n")
    with pytest.raises(RuntimeError, match="ancestor OOM counters unavailable"):
        telemetry.verify_limits(group, receipt, root=tmp_path)
    (parent / "memory.events").write_text("oom 0\noom_kill 0\n")

    custom_limit = 6 * 2**30
    (group / "memory.max").write_text(f"{custom_limit}\n")
    telemetry.verify_limits(
        group, {**receipt, "memory.max": custom_limit}, root=tmp_path, limit_bytes=custom_limit
    )
    (group / "memory.max").write_text(f"{11 * 2**30}\n")
    (parent / "memory.max").write_text("123\n")
    with pytest.raises(RuntimeError, match="ancestor"):
        telemetry.verify_limits(group, receipt, root=tmp_path)
    with pytest.raises(RuntimeError, match="expected"):
        telemetry.verify_limits(group, {**receipt, "memory.swap.max": "max"}, root=tmp_path)


@pytest.mark.parametrize(
    "backend,steps,scope,extra,depth,sdpa",
    [
        ("diffusers_cpu", 6, "steady_5_step_projected", [], 1, "auto"),
        ("ssd_direct_ours", 49, "full_49_step", [], 1, "auto"),
        (
            "ssd_direct_native",
            2,
            "steady_5_step_projected",
            ["--prefetch-depth", "2", "--sdpa-backend", "cudnn"],
            2,
            "cudnn",
        ),
        (
            "ssd_direct_staged",
            2,
            "steady_5_step_projected",
            ["--prefetch-depth", "2", "--sdpa-backend", "cudnn"],
            2,
            "cudnn",
        ),
    ],
)
def test_dry_run_honesty_metadata(tmp_path, backend, steps, scope, extra, depth, sdpa):
    subprocess.run(
        [
            sys.executable,
            "-m",
            driver.__name__,
            "--dry-run",
            "--backend",
            backend,
            "--steps",
            str(steps),
            "--output-dir",
            str(tmp_path),
            *extra,
        ],
        check=True,
        env=_subprocess_env(),
    )
    result = telemetry.read_json(tmp_path / "result.json")
    assert result["status"] == "dry_run"
    assert result["scope"] == scope
    assert result["implementation"] == "faithful_protocol_replica"
    assert result["implementation_applied"] is False
    assert result["synthetic"] is True
    assert result["limits_verified"] is False
    assert result["steps_requested"] == steps
    assert result["prefetch_depth"] == depth
    assert result["sdpa_backend"] == sdpa
    assert result["geometry"]["tokens"] == 12
    assert result["reference_49_step_pflop"] is None
    assert result["timing"]["projected_49_step_s"] is None
    if result["dry_run_execution"] == "tiny_bf16_cpu_forward":
        assert result["steps_completed"] == steps
        assert all(row["cuda_event_s"] is None for row in result["timing"]["steps"])
    else:
        assert result["dry_run_execution"] == "schema_only"
        assert result["steps_completed"] == 0


def test_checkpoint_reads_original_bf16_ranges_without_loading_payload(tmp_path):
    name = "tiny.safetensors"
    header, index = {}, {}
    offset = 0
    for layer in range(TINY.blocks):
        for key, shape in TINY.shapes.items():
            key = f"blocks.{layer}.{key}"
            size = 2 * prod(shape)
            header[key] = {"dtype": "BF16", "shape": shape, "data_offsets": [offset, offset + size]}
            index[key] = name
            offset += size
    telemetry.write_json(tmp_path / "model.safetensors.index.json", {"weight_map": index})
    shard = tmp_path / name

    def write_shard():
        raw = json.dumps(header).encode()
        with shard.open("wb") as handle:
            handle.write(struct.pack("<Q", len(raw)) + raw)
            handle.truncate(8 + len(raw) + offset)
        return 8 + len(raw)

    data_start = write_shard()
    checkpoint = Checkpoint(tmp_path, TINY)
    assert checkpoint.payload_bytes == TINY.block_bytes * TINY.blocks
    assert checkpoint.blocks[0][0].offset == data_start
    assert checkpoint.blocks[1][0].offset == data_start + TINY.block_bytes
    header["blocks.0.attn.k_norm.weight"]["dtype"] = "F16"
    write_shard()
    with pytest.raises(ValueError, match="expected BF16 range"):
        Checkpoint(tmp_path, TINY)

    # Overlapping tensor extents are rejected via shared inferssd.diffusion.parse_safetensors.
    header["blocks.0.attn.k_norm.weight"]["dtype"] = "BF16"
    header["blocks.0.norm2.weight"]["data_offsets"] = list(
        header["blocks.0.norm1.weight"]["data_offsets"]
    )
    write_shard()
    with pytest.raises(ValueError, match="overlap"):
        Checkpoint(tmp_path, TINY)


@pytest.mark.parametrize("shards,alignment", [(2, None), (1, 8192)])
def test_synthetic_checkpoint_and_courier_loader_cpu_parity(tmp_path, shards, alignment):
    torch = pytest.importorskip("torch")
    from scripts.bench.diffusion.backends import CourierLoader, map_model
    from scripts.bench.diffusion.dit import Stack, inputs

    geom = TINY.with_blocks(3)
    checkpoint = write_synthetic_checkpoint(tmp_path / "syn", geom, seed=42, shards=shards)
    assert checkpoint.payload_bytes == geom.blocks * geom.block_bytes
    assert len(checkpoint.shards) == shards
    storage = None
    if alignment is not None:
        fixture = Path(__file__).parent / "fixtures" / "machine" / "linux-x86-rtx5090.json"
        storage = json.loads(fixture.read_text(encoding="utf-8"))["storage"][0]
        storage["alignment_bytes"] = alignment

    args = inputs(geom, "cpu", seed=7)
    with torch.inference_mode():
        ref_model = Stack(geom, "meta").eval()
        map_model(ref_model, checkpoint)
        ref_out = ref_model(*args)
        assert torch.isfinite(ref_out).all().item()

        if not hasattr(os, "preadv"):
            pytest.skip("os.preadv unavailable")

        stream_model = Stack(geom, "meta").eval()
        with ExitStack() as resources:
            loader = CourierLoader(
                checkpoint,
                workers=1,
                resources=resources,
                storage=storage,
                prefetch_depth=1,
                io_backend="python",
                device="cpu",
                coalesce_reads=True,
                strict_direct=False,
            )
            out = loader.forward(stream_model, args)
            receipt = loader.describe()
        assert torch.equal(out, ref_out)
        assert receipt["payload_read_bytes"] == geom.blocks * geom.block_bytes
        assert receipt["pinned_host_slots"] == 2
        assert receipt["coalesce_reads"] is True

        # Preserved TensorSpec file identity detects shard replacement after checkpoint admission.
        shard0 = checkpoint.shards[0]
        replacement = shard0.with_suffix(".replaced")
        replacement.write_bytes(shard0.read_bytes())
        os.replace(replacement, shard0)
        with ExitStack() as resources:
            stale_loader = CourierLoader(
                checkpoint,
                workers=1,
                resources=resources,
                storage=storage,
                prefetch_depth=1,
                io_backend="python",
                device="cpu",
                coalesce_reads=True,
                strict_direct=False,
            )
            with pytest.raises(OSError) as exc_info:
                stale_loader.forward(Stack(geom, "meta").eval(), args)
            assert exc_info.value.errno == errno.ESTALE


def test_geometry_and_direct_ranges(tmp_path):
    pytest.importorskip("torch")
    from scripts.bench.diffusion.backends import direct_plan, pread_aligned

    assert H3.block_bytes == 1_291_143_680
    assert H3.cu_seqlens == (0, 32620, 32640)
    assert MEDIUM.blocks == 12
    assert MEDIUM.cu_seqlens == (0, 4080, 4096)
    shard = tmp_path / "weights"
    payload = bytes(range(256)) * 26
    shard.write_bytes(payload)
    entries = [
        TensorSlice("a", "test.a", shard, (256,), 3872, 512),
        TensorSlice("b", "test.b", shard, (1024,), 4384, 2048),
    ]
    plan = direct_plan(list(reversed(entries)))
    assert plan.slot_bytes == 8192
    assert len(plan.spans) == 1
    assert plan.spans[0].required == 6432
    assert plan.tensor_offsets == {"a": 3872, "b": 4384}
    if not hasattr(os, "O_DIRECT"):
        pytest.skip("O_DIRECT unavailable")
    try:
        fd = os.open(shard, os.O_RDONLY | os.O_DIRECT)
    except OSError as error:
        pytest.skip(f"temporary filesystem does not support O_DIRECT: {error}")
    try:
        with mmap.mmap(-1, plan.slot_bytes) as buffer, memoryview(buffer) as view:
            assert pread_aligned(fd, view, plan.spans[0]) == len(payload)
            for entry in entries:
                offset = plan.tensor_offsets[entry.name]
                assert (
                    view[offset : offset + entry.nbytes]
                    == payload[entry.offset : entry.offset + entry.nbytes]
                )
    finally:
        os.close(fd)


def test_staged_copy_accepts_odd_host_byte_offset(monkeypatch):
    torch = pytest.importorskip("torch")
    from scripts.bench.diffusion.backends import ReadPlan, Slot, StagedLoader

    # Use CPU tensors to exercise dtype views and copies without a CUDA device.
    stream = SimpleNamespace(wait_event=lambda event: None)
    event = SimpleNamespace(record=lambda stream: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    host = torch.arange(13, dtype=torch.uint8)
    weight = torch.empty((3, 2), dtype=torch.bfloat16)
    slot = Slot(host, memoryview(b""), {"weight": weight}, event, event)
    entry = TensorSlice("weight", "blocks.0.weight", Path("unused"), (3, 2), 1, 12)
    loader = StagedLoader.__new__(StagedLoader)
    loader.checkpoint = SimpleNamespace(blocks=[[entry]])
    loader.plans = [ReadPlan((), {"weight": 1}, 13)]
    loader.prefetch_depth = 1
    loader.slots = [slot]
    loader.stream = stream
    loader.direct_read_bytes = loader.payload_bytes = 0
    monkeypatch.setattr(loader, "_stage", lambda index: [])

    linear = torch.nn.Linear(2, 3, bias=False, dtype=torch.bfloat16)
    loader.forward(SimpleNamespace(blocks=[linear]), (torch.ones((1, 2), dtype=torch.bfloat16),))
    assert torch.equal(weight.view(torch.uint8).flatten(), host[1:])


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_staged_loader_lookahead_and_slot_reuse(tmp_path, monkeypatch, depth):
    torch = pytest.importorskip("torch")
    from scripts.bench.diffusion.backends import StagedLoader

    if not hasattr(os, "O_DIRECT"):
        pytest.skip("O_DIRECT unavailable")
    shard = tmp_path / "weights"
    count = 2 * (depth + 1) + 1
    values = torch.arange(1, count + 1, dtype=torch.bfloat16)
    shard.write_bytes(bytes(values.view(torch.uint8).tolist()))
    checkpoint = SimpleNamespace(
        shards=[shard],
        blocks=[
            [TensorSlice("weight", f"blocks.{index}.weight", shard, (1,), index * 2, 2)]
            for index in range(count)
        ],
    )

    open_file = os.open
    allocate = torch.empty

    def open_weights(path, flags, *args, **kwargs):
        if path == shard:
            flags &= ~os.O_DIRECT
        return open_file(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", open_weights)
    monkeypatch.setattr(torch, "empty", lambda *args, dtype, **kwargs: allocate(*args, dtype=dtype))
    trace = []

    class Stream:
        def wait_event(self, event):
            assert event.stream is (compute if self is copy else copy)
            trace.append(("wait", self, event))

        def wait_stream(self, stream):
            assert self is copy and stream is compute

        def synchronize(self):
            assert self is copy

    class Event:
        def record(self, stream):
            self.stream = stream
            trace.append(("record", stream, self))

        def synchronize(self):
            trace.append(("sync", self.stream, self))

    compute, copy = Stream(), Stream()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: compute)
    monkeypatch.setattr(torch.cuda, "Stream", lambda: copy)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", Event)

    class Block(torch.nn.Module):
        def __init__(self, index):
            super().__init__()
            self.weight = torch.nn.Parameter(allocate(1, device="meta", dtype=torch.bfloat16))
            self.index = index

        def forward(self, x):
            assert self.weight.item() == self.index + 1
            trace.append(("compute", self.index))
            return x + self.weight

    with ExitStack() as resources:
        loader = StagedLoader(checkpoint, "ssd_direct_staged", 1, resources, prefetch_depth=depth)
        assert len(loader.slots) == depth + 1
        original_stage = loader._stage

        def stage(index):
            trace.append(("stage", index))
            return original_stage(index)

        monkeypatch.setattr(loader, "_stage", stage)
        model = SimpleNamespace(blocks=[Block(index) for index in range(count)])
        with torch.no_grad():
            for run in range(2):
                trace.clear()
                assert (
                    loader.forward(model, (torch.zeros(1, dtype=torch.bfloat16),)).item()
                    == values.sum().item()
                )
                for index in range(count):
                    end = trace.index(("compute", index + 1)) if index + 1 < count else len(trace)
                    issued = trace[:end]
                    disk_queue = [item[1] for item in issued if item[0] == "stage"]
                    assert disk_queue == list(range(min(index + depth, count - 1) + 1))
                for slot in loader.slots:
                    reused = trace.count(("record", copy, slot.copied)) - (run == 0)
                    assert trace.count(("sync", copy, slot.copied)) == reused
                    assert trace.count(("wait", copy, slot.used)) == reused
        receipt = loader.describe()
        assert receipt["pinned_host_slots"] == receipt["gpu_weight_slots"] == depth + 1
        assert receipt["payload_read_bytes"] == count * 2 * 2


@pytest.mark.parametrize("name", ["auto", "cudnn", "flash", "efficient"])
def test_attention_kernel_selects_fused_backends(name):
    torch = pytest.importorskip("torch")
    from scripts.bench.diffusion.backends import attention_kernel

    flags = {
        "cudnn": torch.backends.cuda.cudnn_sdp_enabled,
        "flash": torch.backends.cuda.flash_sdp_enabled,
        "efficient": torch.backends.cuda.mem_efficient_sdp_enabled,
        "math": torch.backends.cuda.math_sdp_enabled,
    }

    def enabled():
        return {backend for backend, query in flags.items() if query()}

    before = enabled()
    with attention_kernel(name):
        assert enabled() == ({"cudnn", "flash", "efficient"} if name == "auto" else {name})
    assert enabled() == before


@pytest.mark.parametrize("full", [False, True])
def test_summary_mfu_and_markdown(tmp_path, full):
    run = tmp_path / "matched"
    run.mkdir()
    steps = 49 if full else 6
    scope = "full_49_step" if full else "steady_5_step_projected"
    receipt = {
        "backend": "diffusers_disk",
        "implementation": "upstream_library:diffusers==1.2.3",
        "implementation_applied": True,
        "scope": scope,
        "status": "pass",
        "workload": driver.WORKLOAD,
        "synthetic": False,
        "limits_verified": True,
        "device_sm_count": 170,
        "steps_completed": steps,
        "steps_requested": steps,
        "timing": {
            "loop_wall_s": 1000.0 if full else 123.0,
            "steady_step_s": 20.0,
            "steady_step_count": steps - 1,
            "projected_49_step_s": None if full else 1000.0,
            "steps": [
                {"start_monotonic_s": 1 + i * 20, "end_monotonic_s": 21 + i * 20}
                for i in range(steps)
            ],
        },
    }
    telemetry.write_json(run / "result.json", receipt)
    telemetry.write_json(
        run / "cgroup_summary.json", {"peak_cgroup_bytes": 11 * 2**30, "oom_kill_delta": 0}
    )
    with (run / "gpu_telemetry.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerows(
            [
                ["monotonic_s", "clocks.sm", "memory.used"],
                [0, 150, 200],
                [4, 2000, 8000],
                [25, 2200, 9000],
                [45, 2400, 8500],
                [46, "N/A", 8800],
                [2000, 500, 2000],
            ]
        )
    peak = 170 * 512 * (2.2 if full else 2.3) / 1000
    row = summary.summarize_run(run / "result.json", tmp_path)
    assert row["loop_wall_s"] == (1000 if full else 123)
    assert row["sm_clock_mean_mhz"] == row["sm_clock_median_mhz"] == (2200 if full else 2300)
    assert row["operating_bf16_peak_tflops"] == pytest.approx(peak)
    assert row["sustained_tflops"] == pytest.approx(136.384698)
    assert row["mfu_percent"] == pytest.approx(100 * 136.384698 / peak)
    assert row["slowdown_vs_resident_ratio"] == pytest.approx([1000 / 629.8, 1000 / 614.4])
    assert row["peak_vram_mib"] == 9000
    oom = tmp_path / "killed"
    oom.mkdir()
    telemetry.write_json(oom / "result.json", {**receipt, "status": "oom", "oom_kill_delta": 1})
    subprocess.run(
        [sys.executable, "-m", summary.__name__, str(tmp_path)],
        check=True,
        env=_subprocess_env(),
    )
    table = (tmp_path / "stage1_table.md").read_text()
    assert scope in table and "upstream_library:diffusers==1.2.3" in table
    assert ("1000.00 (measured)" if full else "1000.00 (projected)") in table
    report = json.loads((tmp_path / "stage1_summary.json").read_text())
    failed = report["runs"][0]
    assert failed["status"] == "oom"
    assert failed["oom_kill_delta"] == 1
    assert failed["mfu_percent"] is None


def test_cli_diffusion_probe(capsys):
    assert cli_main(["diffusion", "probe"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert "platform" in report
    assert "o_direct_available" in report
    assert "preadv_available" in report
    assert "cuda_available" in report
    assert isinstance(report["cuda_devices"], list)


def test_cli_diffusion_isolated_read(tmp_path, capsys):
    if not hasattr(os, "preadv"):
        pytest.skip("os.preadv unavailable")
    sample = tmp_path / "weights.bin"
    payload = bytes(range(256)) * 64  # 16 KiB
    sample.write_bytes(payload)
    rc = cli_main(
        [
            "diffusion",
            "isolated-read",
            str(sample),
            "--workers",
            "1",
            "2",
            "--window-mib",
            "1",
            "--io-backend",
            "python",
            "--allow-fallback",
        ]
    )
    assert rc == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    assert len(lines) == 2
    assert [row["num_workers"] for row in lines] == [1, 2]
    assert all(row["logical_bytes"] == len(payload) for row in lines)
    assert all(row["io_backend"] == "python:preadv" for row in lines)


def test_cli_diffusion_isolated_read_invalid_range(tmp_path, capsys):
    sample = tmp_path / "small.bin"
    sample.write_bytes(b"abc")
    with pytest.raises(SystemExit) as error:
        cli_main(["diffusion", "isolated-read", str(sample), "--offset", "10"])
    assert error.value.code == 2
    assert "select a nonempty range" in capsys.readouterr().err


def test_final_scope_check_failure_invalidates_comparison_and_preserves_evidence(
    tmp_path, monkeypatch
):
    """F5: Mid-run cgroup limit drift fails wrapper, clears limits_verified, and blocks summary."""
    from inferssd.platform.resources import inspect_linux_cgroup_scope as real_inspect

    mount = tmp_path / "cgroup"
    parent = mount / "user.slice"
    leaf = parent / "stage1.scope"
    leaf.mkdir(parents=True)
    proc_cg = tmp_path / "proc_cgroup"
    proc_cg.write_text("0::/user.slice/stage1.scope\n", encoding="utf-8")

    limit_bytes = 11 * 2**30
    (parent / "memory.max").write_text("max\n", encoding="utf-8")
    (parent / "memory.swap.max").write_text("max\n", encoding="utf-8")
    (parent / "memory.events").write_text("oom 0\noom_kill 0\n", encoding="utf-8")
    (leaf / "memory.max").write_text(f"{limit_bytes}\n", encoding="utf-8")
    (leaf / "memory.swap.max").write_text("0\n", encoding="utf-8")
    (leaf / "memory.current").write_text("4096\n", encoding="utf-8")
    (leaf / "memory.peak").write_text("8192\n", encoding="utf-8")
    (leaf / "memory.events").write_text("oom 0\noom_kill 0\n", encoding="utf-8")

    monkeypatch.setattr(telemetry, "pid_cgroup", lambda pid="self": leaf)
    monkeypatch.setattr(
        telemetry,
        "inspect_linux_cgroup_scope",
        lambda budget, **kw: real_inspect(budget, mount=mount, proc_cgroup_path=proc_cg, **kw),
    )

    out_dir = tmp_path / "run_out"

    # Simulate systemd_user_scope launching telemetry.worker in-process against our cgroup fixture.
    # The child writes a completed H3 driver_result.json and widens memory.max from 11 to 22 GiB.
    real_popen = subprocess.Popen

    class _FakeOuterPopen:
        def __init__(self, cmd, **kwargs):
            self._cmd = cmd
            self._env = kwargs.get("env", {})
            self.pid = os.getpid()
            self.returncode = None
            self._ran = False

        def _run_once(self):
            if self._ran:
                return
            self._ran = True
            # Inside worker, run the child command (which mutates memory.max and writes receipt).
            idx = self._cmd.index("_worker")
            worker_out = Path(self._cmd[idx + 1])
            worker_mode = self._cmd[idx + 2]
            child_cmd = self._cmd[idx + 3 :]
            prev_limit = os.environ.get(telemetry.LIMIT_ENV)
            os.environ[telemetry.LIMIT_ENV] = str(limit_bytes)
            try:
                monkeypatch.setattr(telemetry.subprocess, "Popen", real_popen)
                self.returncode = telemetry.worker(
                    worker_out, child_cmd, worker_mode, limit_bytes=limit_bytes
                )
            finally:
                if prev_limit is None:
                    os.environ.pop(telemetry.LIMIT_ENV, None)
                else:
                    os.environ[telemetry.LIMIT_ENV] = prev_limit

        def poll(self):
            self._run_once()
            return self.returncode

        def wait(self, timeout=None):
            self._run_once()
            return self.returncode

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    child_script = tmp_path / "mutate_and_pass.py"
    child_script.write_text(
        "import json, os\n"
        "from pathlib import Path\n"
        f"Path({str(leaf / 'memory.max')!r}).write_text(str(22 * 2**30) + '\\n')\n"
        "out = Path(os.environ['STAGE1_OUTPUT_DIR']) / 'driver_result.json'\n"
        "out.write_text(json.dumps({\n"
        "  'backend': 'ssd_direct_native',\n"
        "  'implementation': 'inferssd.diffusion:Courier',\n"
        "  'implementation_applied': True,\n"
        "  'scope': 'steady_5_step_projected',\n"
        "  'status': 'pass',\n"
        "  'workload': 'h3_shark_geometry_bf16_blocks',\n"
        "  'synthetic': False,\n"
        "  'device_sm_count': 170,\n"
        "  'steps_requested': 6,\n"
        "  'steps_completed': 6,\n"
        "  'timing': {\n"
        "    'loop_wall_s': 123.0,\n"
        "    'steady_step_s': 20.0,\n"
        "    'steady_step_count': 5,\n"
        "    'projected_49_step_s': 1000.0,\n"
        "    'steps': [\n"
        "      {'start_monotonic_s': 1 + i * 20, 'end_monotonic_s': 21 + i * 20}\n"
        "      for i in range(6)\n"
        "    ],\n"
        "  },\n"
        "}))\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(telemetry.subprocess, "Popen", _FakeOuterPopen)
    rc = telemetry.run_scope([sys.executable, str(child_script)], out_dir, memory_limit_gib=11)
    assert rc != 0

    cg_summary = telemetry.read_json(out_dir / "cgroup_summary.json")
    assert cg_summary["limits_verified"] is False
    assert cg_summary["after_scope_error"]
    assert cg_summary["after"]["memory.max"] == 22 * 2**30
    assert cg_summary["oom_kill_delta"] == 0
    assert cg_summary["diagnostics"]

    res = telemetry.read_json(out_dir / "result.json")
    assert res["status"] == "failed"
    assert res["limits_verified"] is False
    assert res["error"]

    row = summary.summarize_run(out_dir / "result.json", tmp_path)
    assert row["status"] == "failed"
    assert row["limits_verified"] is False
    assert row["comparison_49_step_s"] is None
    assert row["mfu_percent"] is None
    assert row["sustained_tflops"] is None


def test_setup_backend_passes_checkpoint_shards_for_profile_drive_matching(tmp_path, monkeypatch):
    """F6: matched_block_bench passes checkpoint shard paths to load_storage_profile."""
    import copy
    from types import ModuleType

    import inferssd.diffusion.config as diff_config

    fixtures = Path(__file__).resolve().parent / "fixtures" / "machine"
    single_drive = fixtures / "linux-x86-rtx5090.json"
    raw_profile = json.loads(single_drive.read_text(encoding="utf-8"))
    drive_a = copy.deepcopy(raw_profile["storage"][0])
    drive_b = copy.deepcopy(raw_profile["storage"][0])
    drive_b["drive_key"] = "nvme:secondary-drive"
    raw_profile["storage"] = [drive_a, drive_b]
    raw_profile["sections"]["storage:nvme:secondary-drive"] = copy.deepcopy(
        raw_profile["sections"][f"storage:{drive_a['drive_key']}"]
    )
    profile_path = tmp_path / "multi_drive.json"
    profile_path.write_text(json.dumps(raw_profile), encoding="utf-8")

    shard_a = tmp_path / "shard-0.safetensors"
    shard_b = tmp_path / "shard-1.safetensors"
    shard_a.write_bytes(b"")
    shard_b.write_bytes(b"")
    fake_checkpoint = SimpleNamespace(shards=[shard_a, shard_b])

    args = SimpleNamespace(
        backend="ssd_direct_native",
        io_backend="native",
        native_lib=None,
        prefetch_depth=1,
        workers=1,
        profile=single_drive,
        memory_limit_gib=11,
    )

    captured_storage: list[object] = []

    class _FakeCourierLoader:
        def __init__(self, checkpoint, workers, resources, **kwargs):
            captured_storage.append(kwargs.get("storage"))

        def active_io_backend(self):
            return "native:io_uring"

        def forward(self, model, arguments):
            return None

        def describe(self):
            return {}

    import scripts.bench.diffusion as diffusion_pkg

    fake_backends = ModuleType("scripts.bench.diffusion.backends")
    fake_backends.CourierLoader = _FakeCourierLoader  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "scripts.bench.diffusion.backends", fake_backends)
    monkeypatch.setattr(diffusion_pkg, "backends", fake_backends, raising=False)

    seen_model_paths: list[list[str]] = []

    def _fake_drive_key(paths):
        seen_model_paths.append(list(paths))
        return "nvme:unprofiled-drive"

    monkeypatch.setattr(diff_config, "model_drive_key", _fake_drive_key)
    with ExitStack() as resources, pytest.raises(ValueError, match="no measurement of the drive"):
        driver.setup_backend(args, {}, lambda: None, resources, None, fake_checkpoint, (), TINY)
    assert seen_model_paths == [[str(shard_a), str(shard_b)]]

    args.profile = profile_path
    monkeypatch.setattr(diff_config, "model_drive_key", lambda paths: "nvme:secondary-drive")
    with ExitStack() as resources:
        driver.setup_backend(args, {}, lambda: None, resources, None, fake_checkpoint, (), TINY)
    assert len(captured_storage) == 1
    assert captured_storage[0]["drive_key"] == "nvme:secondary-drive"


def test_checkpoint_source_selection_precedence_and_conflict(tmp_path, monkeypatch):
    """F7: --synthetic-blocks ignores SSDIFFUSE_CHECKPOINT and rejects explicit --checkpoint."""
    ext_dir = tmp_path / "external_ckpt"
    ext_dir.mkdir()
    monkeypatch.setenv("SSDIFFUSE_CHECKPOINT", str(ext_dir))

    parser = driver.build_parser()
    # Synthetic request ignores SSDIFFUSE_CHECKPOINT so metadata and file source agree.
    syn_args = parser.parse_args(
        ["--backend", "ssd_direct_ours", "--geometry", "tiny", "--synthetic-blocks", "2"]
    )
    assert driver.resolve_checkpoint_source(syn_args) is None

    # Explicit --checkpoint + --synthetic-blocks is rejected.
    conflict_args = parser.parse_args(
        [
            "--backend",
            "ssd_direct_ours",
            "--checkpoint",
            str(ext_dir),
            "--synthetic-blocks",
            "2",
        ]
    )
    with pytest.raises(ValueError, match="mutually exclusive"):
        driver.resolve_checkpoint_source(conflict_args)

    with pytest.raises(SystemExit) as exc_info:
        driver.main(
            [
                "--backend",
                "ssd_direct_ours",
                "--checkpoint",
                str(ext_dir),
                "--synthetic-blocks",
                "2",
                "--no-cgroup",
                "--output-dir",
                str(tmp_path / "conflict_out"),
            ]
        )
    assert exc_info.value.code == 2

    # Non-synthetic request without explicit --checkpoint resolves SSDIFFUSE_CHECKPOINT.
    real_args = parser.parse_args(["--backend", "ssd_direct_ours", "--geometry", "tiny"])
    assert driver.resolve_checkpoint_source(real_args) == ext_dir


def test_unscoped_run_rejects_nonempty_output_dir_without_overwriting_files(tmp_path):
    """F8: --no-cgroup applies the empty-directory guard before writing any files."""
    out_dir = tmp_path / "nonempty"
    out_dir.mkdir()
    sentinel = out_dir / "existing_shard.bin"
    sentinel.write_bytes(b"0123456789")

    with pytest.raises(SystemExit) as exc_info:
        driver.main(
            [
                "--backend",
                "ssd_direct_ours",
                "--no-cgroup",
                "--geometry",
                "tiny",
                "--synthetic-blocks",
                "2",
                "--output-dir",
                str(out_dir),
            ]
        )
    assert exc_info.value.code == 2
    assert sentinel.read_bytes() == b"0123456789"
    assert not (out_dir / "result.json").exists()
    assert not (out_dir / "synthetic_checkpoint").exists()


def test_unscoped_run_applies_gpu_selector_before_cuda_init(tmp_path, monkeypatch):
    """F9: --no-cgroup applies --gpu to CUDA_VISIBLE_DEVICES before CUDA initialization."""
    # Ensure monkeypatch always restores CUDA_VISIBLE_DEVICES even when initially unset.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    # Simulate a fresh process before CUDA initialization even when earlier tests used CUDA.
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_initialized=lambda: False))
    )
    out_dir = tmp_path / "gpu_select_out"
    observed: dict[str, object] = {}

    def _fake_benchmark(args, result, save):
        observed["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES")
        observed["gpu_selector"] = result.get("gpu_selector")
        observed["checkpoint"] = args.checkpoint

    monkeypatch.setattr(driver, "benchmark", _fake_benchmark)
    code = driver.main(
        [
            "--backend",
            "ssd_direct_ours",
            "--no-cgroup",
            "--geometry",
            "tiny",
            "--synthetic-blocks",
            "2",
            "--gpu",
            "1",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert code == 0
    assert observed == {
        "cuda_visible_devices": "1",
        "gpu_selector": "1",
        "checkpoint": None,
    }
    written = telemetry.read_json(out_dir / "result.json")
    assert written["gpu_selector"] == "1"
    assert written["synthetic"] is True

    # If torch.cuda is already initialized with a different selector, fail explicitly.
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_initialized=lambda: True))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(RuntimeError, match="after CUDA initialization"):
        driver._apply_unscoped_gpu_selector("1")
