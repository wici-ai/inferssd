"""Tests for DirectReader, safetensors parsing, span coalescing, CLI, and telemetry.

Adapted from github.com/samuelyeung03/ssdiffuse (Copyright 2026 Samuel Man Hin Yeung,
Apache License 2.0) for InferSSD with Python 3.9+ compatibility and ReadSpan coalescing tests.
"""

from __future__ import annotations

import ctypes
import errno
import json
import mmap
import os
import subprocess
from pathlib import Path
from threading import Barrier, Lock, get_ident
from typing import Any

import pytest

import inferssd.diffusion.telemetry as telemetry_module
from inferssd.diffusion import (
    ALIGNMENT,
    MIB,
    RTX_5090D_REFERENCE_PFLOP,
    DirectIOConfig,
    DirectReader,
    FileRange,
    NvidiaSMISampler,
    ReadStats,
    TensorSpec,
    buffer_skew,
    locate_tensor,
    parse_nvidia_smi_csv,
    parse_safetensors,
    plan_direct_spans,
    resolve_mapped_range,
    rtx_5090d_bf16_mfu,
    rtx_5090d_bf16_roofline_gflops,
)
from inferssd.diffusion.command import main as diffusion_main
from inferssd.diffusion.command import probe_environment


def write_safetensors(path: Path, header: dict[str, Any], payload: bytes) -> int:
    raw = json.dumps(header, separators=(",", ":")).encode()
    path.write_bytes(len(raw).to_bytes(8, "little") + raw + payload)
    return 8 + len(raw)


@pytest.fixture
def checkpoint(tmp_path: Path) -> tuple[Path, int, int, bytes]:
    path = tmp_path / "test checkpoint.safetensors"
    payload = bytes(index % 251 for index in range(5 * ALIGNMENT + 27))
    split = 303
    start = write_safetensors(
        path,
        {
            "__metadata__": {"format": "pt"},
            "first": {"dtype": "U8", "shape": [split], "data_offsets": [0, split]},
            "empty": {"dtype": "F16", "shape": [0], "data_offsets": [split, split]},
            "second": {
                "dtype": "BF16",
                "shape": [(len(payload) - split) // 2],
                "data_offsets": [split, len(payload)],
            },
        },
        payload,
    )
    return path, start, split, payload


def ensure_direct_supported(path: Path) -> None:
    o_direct = getattr(os, "O_DIRECT", None)
    if o_direct is None or not hasattr(os, "preadv"):
        pytest.skip("Linux O_DIRECT is unavailable")
    try:
        fd = os.open(path, os.O_RDONLY | o_direct)
        try:
            with mmap.mmap(-1, ALIGNMENT) as target:
                assert os.preadv(fd, [target], 0) > 0
        finally:
            os.close(fd)
    except OSError as error:
        if error.errno in {errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP}:
            pytest.skip(f"test filesystem lacks 4 KiB direct reads: {error}")
        raise


def mock_direct_descriptors(
    monkeypatch: pytest.MonkeyPatch, path: Path, *, fail_open: bool = False
) -> tuple[set[int], list[tuple[bool, int]]]:
    o_direct = getattr(os, "O_DIRECT", None)
    if o_direct is None or not hasattr(os, "preadv"):
        pytest.skip("Linux O_DIRECT is unavailable")
    original_open = os.open
    direct_fds: set[int] = set()
    opened: list[tuple[bool, int]] = []

    def open_file(name: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        if Path(name) != path:
            return original_open(name, flags, *args, **kwargs)
        direct = bool(flags & o_direct)
        if direct and fail_open:
            raise OSError(errno.EOPNOTSUPP, "mock direct open unsupported")
        fd = original_open(name, flags & ~o_direct, *args, **kwargs)
        opened.append((direct, fd))
        if direct:
            direct_fds.add(fd)
        return fd

    monkeypatch.setattr(os, "open", open_file)
    return direct_fds, opened


def test_safetensors_offsets(checkpoint: tuple[Path, int, int, bytes]) -> None:
    path, start, split, payload = checkpoint
    specs = parse_safetensors(path)
    assert set(specs) == {"first", "empty", "second"}
    assert specs["first"] == TensorSpec(FileRange(path, start, split), (split,), "U8")
    assert specs["empty"].source == FileRange(path, start + split, 0)
    assert specs["empty"].source.span == 0
    assert specs["second"].source == FileRange(path, start + split, len(payload) - split)
    assert specs["second"].source.offset + specs["second"].source.nbytes == path.stat().st_size


@pytest.mark.parametrize(
    "header",
    [
        {"x": {"dtype": "U8", "shape": [1], "data_offsets": [0, 2]}},
        {"x": {"dtype": "U8", "shape": [1], "data_offsets": [1, 1]}},
        {"x": {"dtype": "U8", "shape": [-1], "data_offsets": [0, 1]}},
        {"x": {"dtype": "U8", "shape": [1], "data_offsets": [0, True]}},
        {
            "x": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]},
            "y": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]},
        },
    ],
)
def test_safetensors_rejects_invalid_metadata(tmp_path: Path, header: dict[str, Any]) -> None:
    path = tmp_path / "invalid.safetensors"
    write_safetensors(path, header, b"x")
    with pytest.raises(ValueError):
        parse_safetensors(path)
    path.write_bytes(b"\xff" * 8)
    with pytest.raises(ValueError, match="header length"):
        parse_safetensors(path)


def test_maps_lookup_with_nonzero_file_offset_and_spaces(tmp_path: Path) -> None:
    if not hasattr(os, "makedev") or not os.path.exists("/proc/self/maps"):
        pytest.skip("/proc/self/maps is unavailable")
    path = tmp_path / "mapped file.bin"
    path.write_bytes(b"x" * (3 * mmap.PAGESIZE))
    with path.open("rb") as stream:
        with mmap.mmap(
            stream.fileno(), mmap.PAGESIZE, access=mmap.ACCESS_COPY, offset=mmap.PAGESIZE
        ) as mapped:
            address = ctypes.addressof(ctypes.c_char.from_buffer(mapped))

            class Tensor:
                is_cpu = True

                def is_contiguous(self) -> bool:
                    return True

                def data_ptr(self) -> int:
                    return address + 11

                def numel(self) -> int:
                    return 7

                def element_size(self) -> int:
                    return 2

            assert locate_tensor(Tensor()) == FileRange(path.as_posix(), mmap.PAGESIZE + 11, 14)
            with pytest.raises(ValueError, match="live file extent"):
                resolve_mapped_range(address + mmap.PAGESIZE - 1, 2)
            path.unlink()
            with pytest.raises(ValueError, match="live file extent"):
                locate_tensor(Tensor())


@pytest.mark.parametrize("workers", [1, 4])
def test_actual_direct_reads_cover_unaligned_checkpoint_eof(
    checkpoint: tuple[Path, int, int, bytes], workers: int
) -> None:
    path, _, split, payload = checkpoint
    ensure_direct_supported(path)
    source = parse_safetensors(path)["second"].source
    assert source.skew and path.stat().st_size % ALIGNMENT
    config = DirectIOConfig(num_workers=workers, chunk_bytes=ALIGNMENT, io_backend="python")
    with DirectReader(config) as reader:
        assert reader.active_backend == "python:preadv"
        with mmap.mmap(-1, source.span + ALIGNMENT) as raw, memoryview(raw) as target:
            stats = reader.read_aligned_into(source, target)
            assert stats == ReadStats(
                source.nbytes, source.nbytes, 0, path.stat().st_size - source.aligned_offset
            )
            assert target[source.skew : source.skew + source.nbytes].tobytes() == payload[split:]
            with pytest.raises(ValueError, match="aligned"):
                reader.read_aligned_into(source, target[1:])
        out = bytearray(source.nbytes + 1)
        assert reader.read_into((path, source.offset, source.nbytes), out) == stats
        assert out == payload[split:] + b"\0"
    with pytest.raises(RuntimeError, match="closed"):
        reader.read_into(source, out)


def test_four_concurrent_preadv_calls(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = tmp_path / "parallel.bin"
    data = b"".join(bytes([page]) * ALIGNMENT for page in range(3)) + b"tail"
    path.write_bytes(data)
    direct_fds, _ = mock_direct_descriptors(monkeypatch, path)
    original = os.preadv
    barrier = Barrier(4, timeout=5)
    threads: set[int] = set()
    lock = Lock()

    def preadv(fd: int, views: list[memoryview], offset: int) -> int:
        assert fd in direct_fds
        assert offset % ALIGNMENT == buffer_skew(views[0]) == 0
        assert len(views[0]) == ALIGNMENT
        with lock:
            threads.add(get_ident())
        barrier.wait()
        return original(fd, views, offset)

    monkeypatch.setattr(os, "preadv", preadv)
    config = DirectIOConfig(num_workers=4, chunk_bytes=ALIGNMENT, io_backend="python")
    with DirectReader(config) as reader:
        out = bytearray(len(data))
        assert reader.read_into((path, 0, len(data)), out) == ReadStats(
            len(data), len(data), 0, len(data)
        )
        assert out == data
    assert len(threads) == 4


@pytest.mark.parametrize("failure", ["open", "preadv", "short", "mixed"])
@pytest.mark.parametrize("strict", [True, False])
def test_fallback_accounting(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failure: str, strict: bool
) -> None:
    path = tmp_path / "fallback.bin"
    data = bytes(index % 233 for index in range(2 * ALIGNMENT + 99))
    path.write_bytes(data)
    direct_fds, opened = mock_direct_descriptors(monkeypatch, path, fail_open=failure == "open")
    original = os.preadv

    def preadv(fd: int, views: list[memoryview], offset: int) -> int:
        if fd in direct_fds:
            if failure == "preadv" or (failure == "mixed" and offset > 0):
                raise OSError(errno.EINVAL, "mock direct read unsupported")
            if failure == "short":
                return original(fd, [views[0][:31]], offset)
        return original(fd, views, offset)

    monkeypatch.setattr(os, "preadv", preadv)
    source = FileRange(path, 13, ALIGNMENT + 25)
    out = bytearray(source.nbytes)
    config = DirectIOConfig(strict_direct=strict, chunk_bytes=ALIGNMENT, io_backend="python")
    with DirectReader(config) as reader:
        if strict:
            with pytest.raises(OSError) as error:
                reader.read_into(source, out)
            expected = {
                "open": errno.EOPNOTSUPP,
                "preadv": errno.EINVAL,
                "short": errno.EIO,
                "mixed": errno.EINVAL,
            }
            assert error.value.errno == expected[failure]
            assert all(direct for direct, _ in opened)
        else:
            stats = reader.read_into(source, out)
            assert out == data[source.offset : source.offset + source.nbytes]
            direct = {"open": 0, "preadv": 0, "short": 49, "mixed": ALIGNMENT - 13}[failure]
            padding = {"open": 0, "preadv": 0, "short": 13, "mixed": 13}[failure]
            assert stats == ReadStats(
                source.nbytes, direct, source.nbytes - direct, source.nbytes + padding
            )
            assert any(not direct for direct, _ in opened)
    for _, fd in opened:
        with pytest.raises(OSError, match="Bad file descriptor"):
            os.fstat(fd)


def test_reader_rejects_replaced_manifest_file(
    checkpoint: tuple[Path, int, int, bytes], monkeypatch: pytest.MonkeyPatch
) -> None:
    path, _, _, _ = checkpoint
    source = parse_safetensors(path)["first"].source
    replacement = path.with_suffix(".new")
    replacement.write_bytes(path.read_bytes())
    replacement.replace(path)
    mock_direct_descriptors(monkeypatch, path)
    with DirectReader(DirectIOConfig(io_backend="python")) as reader:
        with pytest.raises(OSError) as error:
            reader.read_into(source, bytearray(source.nbytes))
    assert error.value.errno == errno.ESTALE


def test_plan_direct_spans_coalescing_and_splitting(tmp_path: Path) -> None:
    shard_a = tmp_path / "a.bin"
    shard_b = tmp_path / "b.bin"
    data_a = bytes(i % 251 for i in range(6 * ALIGNMENT + 111))
    data_b = bytes((i * 7) % 251 for i in range(2 * ALIGNMENT + 37))
    shard_a.write_bytes(data_a)
    shard_b.write_bytes(data_b)

    # Adjacent ranges on shard_a (out of order), a gapped range on shard_a,
    # a range on shard_b, and an empty range.
    ranges = {
        "a2": FileRange(shard_a, 3872 + 512, 2048),
        "a1": FileRange(shard_a, 3872, 512),
        "empty": FileRange(shard_a, 100, 0),
        "a_gap": FileRange(shard_a, 4 * ALIGNMENT + 19, ALIGNMENT + 73),
        "b1": FileRange(shard_b, 513, ALIGNMENT + 17),
    }

    spans = plan_direct_spans(ranges, max_span_bytes=32 * MIB)
    # 3 runs: [a1+a2], [a_gap], [b1]
    assert len(spans) == 3
    first = spans[0]
    assert first.file_offset == 0
    assert first.span_bytes == 2 * ALIGNMENT
    assert first.payload_start == 3872
    assert first.payload_end == 3872 + 512 + 2048
    assert first.logical_bytes == 2560
    assert [(s.key, s.offset_in_span, s.slot_offset) for s in first.slices] == [
        ("a1", 3872, 3872),
        ("a2", 4384, 4384),
    ]
    # Second run starts immediately after first run's aligned slot footprint.
    assert spans[1].slot_offset == first.span_bytes
    assert spans[2].slot_offset == spans[1].slot_offset + spans[1].span_bytes

    # Splitting a single large tensor across max_span_bytes keeps contiguous slot offsets.
    large = {"big": FileRange(shard_a, 17, 3 * ALIGNMENT + 29)}
    split_spans = plan_direct_spans(large, max_span_bytes=2 * ALIGNMENT)
    assert len(split_spans) == 2
    assert split_spans[0].file_offset == 0
    assert split_spans[0].span_bytes == 2 * ALIGNMENT
    assert split_spans[0].slot_offset == 0
    assert split_spans[0].payload_start == 17
    assert split_spans[0].payload_end == 2 * ALIGNMENT
    assert len(split_spans[0].slices) == 1 and split_spans[0].slices[0].slot_offset == 17

    assert split_spans[1].file_offset == 2 * ALIGNMENT
    assert split_spans[1].span_bytes == 2 * ALIGNMENT
    assert split_spans[1].slot_offset == 2 * ALIGNMENT
    assert split_spans[1].payload_start == 0
    assert split_spans[1].payload_end == ALIGNMENT + 17 + 29
    assert split_spans[1].slices == ()
    assert sum(s.logical_bytes for s in split_spans) == large["big"].nbytes

    # Sequence input also works.
    seq_spans = plan_direct_spans([FileRange(shard_a, 0, 100), FileRange(shard_a, 100, 200)])
    assert len(seq_spans) == 1
    assert seq_spans[0].logical_bytes == 300
    assert [s.key for s in seq_spans[0].slices] == ["0", "1"]

    with pytest.raises(ValueError, match="multiple of 4096"):
        plan_direct_spans(ranges, max_span_bytes=4095)


def test_read_spans_into_real_direct_io(tmp_path: Path) -> None:
    shard_a = tmp_path / "a.bin"
    shard_b = tmp_path / "b.bin"
    data_a = bytes(i % 241 for i in range(4 * ALIGNMENT + 33))
    data_b = bytes((i * 5 + 3) % 241 for i in range(2 * ALIGNMENT + 19))
    shard_a.write_bytes(data_a)
    shard_b.write_bytes(data_b)
    ensure_direct_supported(shard_a)

    ranges = {
        "a1": FileRange(shard_a, 3900, 500),
        "a2": FileRange(shard_a, 4400, 2 * ALIGNMENT + 11),
        "b1": FileRange(shard_b, 17, 2 * ALIGNMENT + 2),
    }
    spans = plan_direct_spans(ranges, max_span_bytes=2 * ALIGNMENT)
    total_slot = max(span.slot_offset + span.span_bytes for span in spans)

    config = DirectIOConfig(num_workers=2, chunk_bytes=ALIGNMENT, io_backend="python")
    with DirectReader(config) as reader, mmap.mmap(-1, total_slot) as buf, memoryview(buf) as view:
        stats = reader.read_spans_into(spans, view)
        expected_logical = sum(r.nbytes for r in ranges.values())
        assert stats.logical_bytes == expected_logical
        assert stats.direct_bytes == expected_logical
        assert stats.fallback_bytes == 0
        offsets = {item.key: item.slot_offset for span in spans for item in span.slices}
        assert view[offsets["a1"] : offsets["a1"] + 500].tobytes() == data_a[3900:4400]
        assert (
            view[offsets["a2"] : offsets["a2"] + 2 * ALIGNMENT + 11].tobytes()
            == data_a[4400 : 4400 + 2 * ALIGNMENT + 11]
        )
        assert (
            view[offsets["b1"] : offsets["b1"] + 2 * ALIGNMENT + 2].tobytes()
            == data_b[17 : 17 + 2 * ALIGNMENT + 2]
        )


def test_isolated_read_cli(
    checkpoint: tuple[Path, int, int, bytes],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path, _, _, _ = checkpoint
    mock_direct_descriptors(monkeypatch, path)
    assert (
        diffusion_main(
            [
                "isolated-read",
                str(path),
                "--offset",
                "11",
                "--workers",
                "1",
                "2",
                "4",
                "--io-backend",
                "python",
            ]
        )
        == 0
    )
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["num_workers"] for row in rows] == [1, 2, 4]
    assert [row["chunk_bytes"] for row in rows] == [4 * MIB, 4 * MIB, 4 * MIB]
    assert all(row["io_backend"] == "python:preadv" for row in rows)
    assert all(
        row["logical_bytes"] == row["direct_bytes"] == path.stat().st_size - 11 for row in rows
    )
    assert all(row["fallback_bytes"] == 0 and row["logical_gb_s"] > 0 for row in rows)


def test_probe_environment_cli(capsys: pytest.CaptureFixture[str]) -> None:
    report = probe_environment()
    assert "platform" in report
    assert "o_direct_available" in report
    assert "cuda_available" in report
    assert isinstance(report["cuda_devices"], list)
    assert diffusion_main(["probe"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["platform"] == report["platform"]
    assert parsed["o_direct_available"] == report["o_direct_available"]


def test_gpu_csv_parser() -> None:
    csv_text = (
        "index, clocks.current.sm [MHz], clocks.current.memory [MHz], power.draw [W], "
        "temperature.gpu, utilization.gpu [%], memory.used [MiB], clocks_event_reasons.active\n"
        "0, 2450 MHz, 14000 MHz, 382.25 W, 71 C, 97 %, 25001 MiB, 0x0000000000000044\n"
        "1, 500, 405, [N/A], 29, 0, 9, 000\n"
        "2, N/A, [Not Supported], 190.25, 74, 91, 23000, [Not Supported]\n"
        "2450, 14000, 390.1, 72, 99, 25000, 64\n"
    )
    power_and_thermal, idle, unavailable, thermal = parse_nvidia_smi_csv(csv_text, timestamp_s=42.5)
    assert power_and_thermal.timestamp_s == 42.5 and power_and_thermal.gpu_index == 0
    assert power_and_thermal.sm_clock_mhz == 2450 and power_and_thermal.mem_clock_mhz == 14000
    assert power_and_thermal.power_w == 382.25 and power_and_thermal.temperature_c == 71
    assert power_and_thermal.utilization_pct == 97 and power_and_thermal.memory_used_mib == 25001
    assert power_and_thermal.sw_power_cap is True and power_and_thermal.hw_thermal_slowdown is True
    assert idle.sw_power_cap is False and idle.hw_thermal_slowdown is False and idle.power_w is None
    assert unavailable.sw_power_cap is None and unavailable.hw_thermal_slowdown is None
    assert unavailable.sm_clock_mhz is None and unavailable.mem_clock_mhz is None
    assert thermal.gpu_index is None and thermal.hw_thermal_slowdown is True
    assert thermal.sw_power_cap is False
    with pytest.raises(ValueError, match="columns"):
        parse_nvidia_smi_csv("0, 2500, 14000")


def test_gpu_sampler_with_legacy_query(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []

    def fake_run(args: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
        calls.append(list(args))
        assert timeout == 2.0
        if "clocks_event_reasons.active" in args[-1]:
            return subprocess.CompletedProcess(args, 2, "Unknown clocks_event_reasons.active", "")
        return subprocess.CompletedProcess(args, 0, "1, 2400, 14000, 420.0, 75, 99, 25000, 0x4", "")

    monkeypatch.setattr(telemetry_module, "run_captured", fake_run)
    (sample,) = NvidiaSMISampler(gpu=1, timeout_s=2.0).sample()
    assert calls[0][1:4] == ["--format=csv,noheader,nounits", "--id", "1"]
    assert calls[1][-1].endswith("clocks_throttle_reasons.active")
    assert sample.timestamp_s is not None and sample.gpu_index == 1
    assert sample.sw_power_cap is True and sample.hw_thermal_slowdown is False


def test_rtx_5090d_bf16_mfu() -> None:
    assert RTX_5090D_REFERENCE_PFLOP == 136.384698
    peak = rtx_5090d_bf16_roofline_gflops(2.4)
    assert peak == pytest.approx(208_896)
    seconds_at_peak = RTX_5090D_REFERENCE_PFLOP * 1e6 / peak
    assert rtx_5090d_bf16_mfu(seconds_at_peak, 2.4) == pytest.approx(1)
    assert rtx_5090d_bf16_mfu(2 * seconds_at_peak, 2.4) == pytest.approx(0.5)
    assert rtx_5090d_bf16_mfu(0.5 * seconds_at_peak, 2.4) == pytest.approx(2)
    assert rtx_5090d_bf16_mfu(5, 2.4, workload_pflop=0) == 0
    with pytest.raises(ValueError):
        rtx_5090d_bf16_mfu(0, 2.4)
    with pytest.raises(ValueError):
        rtx_5090d_bf16_mfu(5, float("nan"))
    with pytest.raises(ValueError):
        rtx_5090d_bf16_mfu(5, 2.4, workload_pflop=-1)


def test_storage_profile_derives_io_policy_across_frozen_machines() -> None:
    from inferssd.diffusion import (
        DEFAULT_REQUEST_BYTES,
        DEFAULT_RING_DEPTH,
        derive_courier_config,
        derive_direct_io_config,
        load_storage_profile,
    )

    fixtures = Path(__file__).resolve().parent / "fixtures" / "machine"
    linux_storage = load_storage_profile(fixtures / "linux-x86-rtx5090.json")
    mac_storage = load_storage_profile(fixtures / "macos-m5.json")
    win_storage = load_storage_profile(fixtures / "windows-x64-igpu.json")

    # Derived chunk and queue depth come from measured storage knees and respect qd_cap.
    linux_cfg = derive_direct_io_config(linux_storage, workload_span_bytes=64 * MIB)
    assert linux_cfg.io_backend == "native"
    assert linux_cfg.alignment_bytes == linux_storage["alignment_bytes"]
    assert linux_cfg.chunk_bytes in {item["bytes"] for item in linux_storage["knee"]}
    assert linux_cfg.ring_depth in {item["qd"] for item in linux_storage["knee"]}

    mac_cfg = derive_direct_io_config(mac_storage, workload_span_bytes=64 * MIB)
    assert mac_storage["qd_cap"] == 8
    assert mac_cfg.ring_depth is not None and mac_cfg.ring_depth <= 8

    win_cfg = derive_direct_io_config(win_storage, workload_span_bytes=64 * MIB)
    assert win_cfg.chunk_bytes in {item["bytes"] for item in win_storage["knee"]}

    # Small workload span selects fitting probed request size rather than oversizing.
    small_cfg = derive_direct_io_config(linux_storage, workload_span_bytes=2 * MIB)
    assert small_cfg.chunk_bytes == 1 * MIB

    # Unprofiled fallback uses documented defaults and scales coalesce cap to one ring wave.
    unprofiled = derive_courier_config(64 * MIB)
    assert unprofiled.direct_io.chunk_bytes == DEFAULT_REQUEST_BYTES
    assert unprofiled.direct_io.effective_ring_depth >= DEFAULT_RING_DEPTH
    assert unprofiled.effective_coalesce_max_bytes == min(
        64 * MIB,
        (unprofiled.direct_io.chunk_bytes or DEFAULT_REQUEST_BYTES)
        * unprofiled.direct_io.effective_ring_depth,
    )


def test_isolated_read_cli_with_machine_profile_and_mismatched_drive(
    checkpoint: tuple[Path, int, int, bytes],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import inferssd.diffusion.config as cfg_mod
    from inferssd.diffusion import DEFAULT_REQUEST_BYTES, DEFAULT_RING_DEPTH, load_storage_profile

    path, _, _, _ = checkpoint
    mock_direct_descriptors(monkeypatch, path)
    profile = Path(__file__).resolve().parent / "fixtures" / "machine" / "macos-m5.json"
    mac_drive_key = load_storage_profile(profile)["drive_key"]

    # Unmatched drive raises ValueError instead of silently using storage[0].
    monkeypatch.setattr(cfg_mod, "model_drive_key", lambda paths: "linux:nvme:other-drive")
    with pytest.raises(ValueError, match="no measurement of the drive"):
        load_storage_profile(profile, model_paths=[str(path)])

    # Default unprofiled isolated-read uses conservative depth=4 and 1-wave (16 MiB) window.
    assert diffusion_main(["isolated-read", str(path), "--io-backend", "python"]) == 0
    unprofiled_rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(unprofiled_rows) == 1
    assert unprofiled_rows[0]["ring_depth"] == DEFAULT_RING_DEPTH
    assert unprofiled_rows[0]["chunk_bytes"] == DEFAULT_REQUEST_BYTES
    assert unprofiled_rows[0]["window_bytes"] == DEFAULT_REQUEST_BYTES * DEFAULT_RING_DEPTH

    # Matched drive loads profile knee/qd_cap and sizes default window to one ring wave.
    monkeypatch.setattr(cfg_mod, "model_drive_key", lambda paths: mac_drive_key)
    assert (
        diffusion_main(
            ["isolated-read", str(path), "--profile", str(profile), "--io-backend", "python"]
        )
        == 0
    )
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(rows) == 1
    assert rows[0]["ring_depth"] <= 8
    assert rows[0]["chunk_bytes"] in {1 * MIB, 4 * MIB, 16 * MIB}
    assert rows[0]["window_bytes"] == rows[0]["chunk_bytes"] * rows[0]["ring_depth"]


def test_gpu_csv_parser_multi_value_mask() -> None:
    csv_text = "0, 2280, 14001, 362.3, 67, 93, 7118, 0x10, 0x02\n"
    (sample,) = parse_nvidia_smi_csv(csv_text, timestamp_s=1.0)
    assert sample.clocks_event_reasons_active == (0x10 | 0x02)
    assert sample.clocks_event_reasons_raw == "0x10,0x02"
