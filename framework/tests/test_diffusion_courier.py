"""Tests for Courier ring staging, pipelining, lookahead, and live CUDA transfers.

Adapted from github.com/samuelyeung03/ssdiffuse (Copyright 2026 Samuel Man Hin Yeung,
Apache License 2.0) for InferSSD with coalesced span staging and live CUDA verification.
"""

from __future__ import annotations

import ctypes
import errno
import json
import mmap
import os
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from pathlib import Path
from threading import Event, current_thread, get_ident
from typing import Any

import pytest

import inferssd.diffusion.courier as courier_module
from inferssd.diffusion import (
    ALIGNMENT,
    MIB,
    Courier,
    CourierConfig,
    CPUBackend,
    DirectIOConfig,
    DirectReader,
    FileRange,
    TensorSpec,
    parse_safetensors,
    required_slot_bytes,
)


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


class TraceEvent:
    def __init__(self, backend: TraceBackend, stream: Any) -> None:
        self.backend = backend
        self.stream = stream
        self.done = False

    def synchronize(self) -> None:
        self.backend.calls.append(("sync", self))
        self.done = True

    def query(self) -> bool:
        return self.done

    def elapsed_time(self, end: Any) -> float:
        return 0.75


class TraceBackend(CPUBackend):
    timed_copies = True

    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []
        self.hosts: list[memoryview] = []
        self.allocations = 0
        self.copy_hook: Any = None

    def allocate_host(self, size: int) -> Any:
        host = super().allocate_host(size)
        self.hosts.append(host.raw)
        return host

    def allocate_device(self, size: int) -> memoryview:
        self.allocations += 1
        return super().allocate_device(size)

    def copy(self, target: memoryview, host: Any, offset: int, size: int) -> None:
        self.calls.append(("copy", offset, size))
        if self.copy_hook is not None:
            self.copy_hook()
        super().copy(target, host, offset, size)

    def record(self, stream: Any = None, *, timing: bool = False) -> TraceEvent:
        event = TraceEvent(self, stream)
        self.calls.append(("record", event, timing))
        return event

    def handoff(self, stream: Any, event: Any, tensors: Any) -> None:
        self.calls.append(("handoff", stream, event, tuple(tensors)))

    def wait_to_copy(self, event: Any) -> None:
        self.calls.append(("copy_wait", event))

    def synchronize_copy(self) -> None:
        self.calls.append(("copy_drain",))


@pytest.mark.parametrize("coalesce", [False, True])
@pytest.mark.parametrize("mode", ["block", "tensor_pipeline"])
@pytest.mark.parametrize("preallocate", [False, True])
def test_courier_double_buffer_and_close(
    checkpoint: tuple[Path, int, int, bytes],
    monkeypatch: pytest.MonkeyPatch,
    coalesce: bool,
    mode: str,
    preallocate: bool,
) -> None:
    path, _, split, payload = checkpoint
    mock_direct_descriptors(monkeypatch, path)
    weights = parse_safetensors(path)
    assert required_slot_bytes(weights) == sum(spec.source.span for spec in weights.values())
    assert required_slot_bytes(weights, coalesce=True) <= required_slot_bytes(weights)
    backend = TraceBackend()
    config = CourierConfig(
        required_slot_bytes(weights, coalesce=coalesce),
        direct_io=DirectIOConfig(io_backend="python"),
        mode=mode,  # type: ignore[arg-type]
        preallocate_gpu_slots=preallocate,
        device="cpu",
        coalesce_reads=coalesce,
    )
    with Courier(config, backend=backend) as courier:
        assert backend.allocations == (2 if preallocate else 0)
        first = courier.prefetch("first", weights)
        second = courier.prefetch("second", weights)
        assert first.telemetry().slot == 0 and second.telemetry().slot == 1
        with pytest.raises(RuntimeError, match="all courier slots"):
            courier.prefetch("third", weights)
        assert len([call for call in backend.calls if call[0] == "sync"]) == 0
        tensors = first.wait("compute")
        assert tensors["first"].tobytes() == payload[:split]
        assert tensors["empty"].tobytes() == b""
        assert tensors["second"].tobytes() == payload[split:]
        assert backend.calls[-1][:2] == ("handoff", "compute")
        first_ready = backend.calls[-1][2]
        with pytest.raises(RuntimeError, match="another compute stream"):
            first.wait("other")

        assert first.telemetry().h2d_gpu_ms is None
        first.release()
        if preallocate:
            first_compute = backend.calls[-1][1]
            assert first_compute.stream == "compute"
        third = courier.prefetch("third", weights)
        assert third.telemetry().slot == 0
        assert ("sync", first_ready) in backend.calls
        if preallocate:
            assert ("copy_wait", first_compute) in backend.calls
            assert backend.allocations == 2
            assert third.telemetry().alloc_wait_s == 0
        else:
            assert backend.allocations == 3 * len(weights)
            assert not any(call[0] == "copy_wait" for call in backend.calls)

        stats = third.telemetry(wait=True)
        assert stats.layer == "third"
        assert stats.logical_bytes == stats.direct_bytes == len(payload)
        assert stats.fallback_bytes == 0
        assert stats.syscall_bytes >= stats.logical_bytes
        assert stats.h2d_gpu_ms == pytest.approx(1.5)
        second.wait("other compute")
    assert ("copy_drain",) in backend.calls
    with pytest.raises(RuntimeError, match="released"):
        second.wait("other compute")
    with pytest.raises(RuntimeError, match="closed"):
        courier.prefetch("fourth", weights)
    for view in backend.hosts:
        with pytest.raises(ValueError, match="released memoryview"):
            len(view)
    courier.close()
    assert first.telemetry().h2d_gpu_ms == pytest.approx(1.5)


def test_pipeline_reads_next_aligned_window_before_first_copy_finishes(
    checkpoint: tuple[Path, int, int, bytes], monkeypatch: pytest.MonkeyPatch
) -> None:
    path, _, split, payload = checkpoint
    mock_direct_descriptors(monkeypatch, path)
    specs = parse_safetensors(path)
    weights = {name: specs[name] for name in ("first", "second")}
    second_read = Event()
    copy_started = Event()
    reads: list[tuple[int, int]] = []
    original = DirectReader.read_aligned_into
    caller = get_ident()

    def read(reader: DirectReader, source: Any, target: Any) -> Any:
        address = ctypes.addressof(ctypes.c_char.from_buffer(target))
        assert address % ALIGNMENT == 0
        assert get_ident() != caller
        reads.append((address, len(target)))
        if source == weights["second"].source:
            second_read.set()
            assert copy_started.wait(5)
        return original(reader, source, target)

    monkeypatch.setattr(DirectReader, "read_aligned_into", read)
    backend = TraceBackend()

    def finish_copy() -> None:
        copy_started.set()
        assert second_read.wait(5)

    backend.copy_hook = finish_copy
    config = CourierConfig(
        required_slot_bytes(weights),
        direct_io=DirectIOConfig(io_backend="python"),
        mode="tensor_pipeline",
        coalesce_reads=False,
    )
    with Courier(config, backend=backend) as courier:
        with courier.prefetch("overlap", weights) as transfer:
            tensors = transfer.wait()
            assert tensors["first"].tobytes() == payload[:split]
            assert tensors["second"].tobytes() == payload[split:]
    assert reads[0][0] + reads[0][1] == reads[1][0]


def test_pipeline_coalesced_spans_overlap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "split_spans.bin"
    # Two separated runs so coalescing yields 2 spans.
    data = bytes(i % 229 for i in range(4 * ALIGNMENT))
    path.write_bytes(data)
    mock_direct_descriptors(monkeypatch, path)
    weights = {
        "a": TensorSpec(FileRange(path, 0, 512), (512,), "U8"),
        "b": TensorSpec(FileRange(path, 2 * ALIGNMENT, 1024), (1024,), "U8"),
    }
    second_read = Event()
    copy_started = Event()
    original = DirectReader.read_spans_into

    def read_spans(reader: DirectReader, spans: Any, target: Any) -> Any:
        if spans and spans[0].file_offset == 2 * ALIGNMENT:
            second_read.set()
            assert copy_started.wait(5)
        return original(reader, spans, target)

    monkeypatch.setattr(DirectReader, "read_spans_into", read_spans)
    backend = TraceBackend()

    def finish_copy() -> None:
        copy_started.set()
        assert second_read.wait(5)

    backend.copy_hook = finish_copy
    config = CourierConfig(
        required_slot_bytes(weights, coalesce=True),
        direct_io=DirectIOConfig(io_backend="python"),
        mode="tensor_pipeline",
        coalesce_reads=True,
    )
    with Courier(config, backend=backend) as courier:
        with courier.prefetch("overlap", weights) as transfer:
            tensors = transfer.wait()
            assert tensors["a"].tobytes() == data[:512]
            assert tensors["b"].tobytes() == data[2 * ALIGNMENT : 2 * ALIGNMENT + 1024]


@pytest.mark.parametrize("coalesce", [False, True])
def test_pipeline_failure_drains_copy_and_allows_retry(
    checkpoint: tuple[Path, int, int, bytes],
    monkeypatch: pytest.MonkeyPatch,
    coalesce: bool,
) -> None:
    path, _, _, payload = checkpoint
    mock_direct_descriptors(monkeypatch, path)
    weights = parse_safetensors(path)
    backend = TraceBackend()

    def fail() -> None:
        raise RuntimeError("copy issue failed")

    backend.copy_hook = fail
    config = CourierConfig(
        required_slot_bytes(weights),
        direct_io=DirectIOConfig(io_backend="python"),
        mode="tensor_pipeline",
        background_thread=False,
        coalesce_reads=coalesce,
    )
    with Courier(config, backend=backend) as courier:
        with pytest.raises(RuntimeError, match="copy issue failed"):
            courier.prefetch("failed", weights)
        assert ("copy_drain",) in backend.calls
        backend.copy_hook = None
        with courier.prefetch("retried", weights) as transfer:
            assert b"".join(view.tobytes() for view in transfer.wait().values()) == payload


def test_default_cpu_backend_and_capacity(
    checkpoint: tuple[Path, int, int, bytes], monkeypatch: pytest.MonkeyPatch
) -> None:
    path, _, _, _ = checkpoint
    mock_direct_descriptors(monkeypatch, path, fail_open=True)
    weights = parse_safetensors(path)
    assert DirectIOConfig().chunk_bytes == 4 * MIB
    assert DirectIOConfig(num_workers=12).num_workers == 12
    with pytest.raises(ValueError, match="positive integer"):
        DirectIOConfig(num_workers=0)
    with pytest.raises(ValueError, match="multiple of 4096"):
        DirectIOConfig(chunk_bytes=4095)
    with Courier(
        CourierConfig(
            ALIGNMENT,
            direct_io=DirectIOConfig(io_backend="python"),
            device="cpu",
            background_thread=False,
        )
    ) as courier:
        with pytest.raises(ValueError, match="slot capacity"):
            courier.prefetch("large", weights)
    config = CourierConfig(
        required_slot_bytes(weights),
        device="cpu",
        direct_io=DirectIOConfig(strict_direct=False, io_backend="python"),
    )
    with Courier(config) as courier, courier.prefetch("cpu", weights) as transfer:
        assert all(view.readonly for view in transfer.wait().values())
        stats = transfer.telemetry(wait=True)
        assert stats.h2d_gpu_ms is None
        assert stats.fallback_bytes == stats.logical_bytes == stats.syscall_bytes
        assert stats.direct_bytes == 0


@pytest.mark.parametrize("mode", ["block", "tensor_pipeline"])
def test_background_prefetch_overlaps_caller_and_collects_on_compute_stream(
    checkpoint: tuple[Path, int, int, bytes],
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    path, _, _, payload = checkpoint
    mock_direct_descriptors(monkeypatch, path)
    weights = parse_safetensors(path)
    reader = DirectReader.read_spans_into
    read_started, allow_read = Event(), Event()
    caller = get_ident()
    copy_threads: set[int] = set()
    backend = TraceBackend()
    backend.copy_hook = lambda: copy_threads.add(get_ident())

    def gated_read(self: DirectReader, spans: Any, target: Any) -> Any:
        assert get_ident() != caller
        read_started.set()
        assert allow_read.wait(5)
        return reader(self, spans, target)

    monkeypatch.setattr(DirectReader, "read_spans_into", gated_read)
    config = CourierConfig(
        required_slot_bytes(weights),
        direct_io=DirectIOConfig(io_backend="python"),
        mode=mode,  # type: ignore[arg-type]
        device="cpu",
    )
    assert config.background_thread
    with Courier(config, backend=backend) as courier:
        try:
            transfer = courier.prefetch(0, weights)
            assert read_started.wait(5)
            with pytest.raises(ValueError, match="already has a reserved"):
                courier.prefetch(0, weights)
            courier.prefetch(1, weights)
            with pytest.raises(RuntimeError, match="all courier slots"):
                courier.prefetch(2, weights)
            assert not backend.calls
            weights.clear()
        finally:
            allow_read.set()

        for layer_id in (0, 1):
            tensors = courier.collect(layer_id, compute_stream="compute")
            assert b"".join(view.tobytes() for view in tensors.values()) == payload
            courier.release(layer_id)
        assert transfer.telemetry().layer == 0
        assert [call[1] for call in backend.calls if call[0] == "handoff"] == [
            "compute",
            "compute",
        ]
        assert len(copy_threads) == 1 and caller not in copy_threads


@pytest.mark.parametrize("depth", [2, 3])
@pytest.mark.parametrize("mode", ["block", "tensor_pipeline"])
def test_preallocated_lookahead_keeps_active_and_queued_layers_valid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, depth: int, mode: str
) -> None:
    path = tmp_path / "weights"
    payloads = [bytes([index + 1]) * ALIGNMENT for index in range(2 * depth + 1)]
    path.write_bytes(b"".join(payloads))
    mock_direct_descriptors(monkeypatch, path)
    read_started, allow_read = Event(), Event()
    original_read = DirectReader.read_spans_into

    def read(reader: DirectReader, spans: Any, target: Any) -> Any:
        if spans and spans[0].file_offset == 2 * ALIGNMENT:
            read_started.set()
            assert allow_read.wait(5)
        return original_read(reader, spans, target)

    monkeypatch.setattr(DirectReader, "read_spans_into", read)
    backend = TraceBackend()
    clock = 0.0
    original_sync = TraceEvent.synchronize
    original_wait = backend.wait_to_copy

    def sync(event: TraceEvent) -> None:
        nonlocal clock
        clock += 0.125
        original_sync(event)

    def wait_to_copy(event: Any) -> None:
        nonlocal clock
        clock += 0.5
        original_wait(event)

    monkeypatch.setattr(courier_module, "perf_counter", lambda: clock)
    monkeypatch.setattr(TraceEvent, "synchronize", sync)
    monkeypatch.setattr(backend, "wait_to_copy", wait_to_copy)
    config = CourierConfig(
        ALIGNMENT,
        direct_io=DirectIOConfig(io_backend="python"),
        num_slots=2,
        prefetch_depth=depth,
        mode=mode,  # type: ignore[arg-type]
        background_thread=True,
        preallocate_gpu_slots=True,
        device="cpu",
    )
    assert config.num_slots == depth + 1

    def submit(courier: Courier, index: int) -> Any:
        spec = TensorSpec(FileRange(path, index * ALIGNMENT, ALIGNMENT), (ALIGNMENT,), "U8")
        return courier.prefetch(index, {"weight": spec})

    with Courier(config, backend=backend) as courier:
        first = submit(courier, 0)
        active = courier.collect(0, "compute")
        try:
            transfers = [first] + [submit(courier, index) for index in range(1, depth + 1)]
            assert read_started.wait(5)
            assert active["weight"].tobytes() == payloads[0]
            assert not any(call[0] in ("sync", "copy_wait") for call in backend.calls)
            assert transfers[1].telemetry().slot == 1
            with pytest.raises(RuntimeError, match="all courier slots"):
                submit(courier, depth + 1)
        finally:
            allow_read.set()

        assert [job.telemetry().slot_sync_s for job in transfers] == [0.0] * (depth + 1)
        weights = [courier.collect(index, "compute")["weight"] for index in range(depth + 1)]
        ready = [call[2] for call in backend.calls if call[0] == "handoff"]
        assert [weight.tobytes() for weight in weights] == payloads[: depth + 1]
        assert len({id(weight.obj) for weight in weights}) == depth + 1

        for released in range(depth):
            new_index = depth + 1 + released
            courier.release(released)
            compute_done = backend.calls[-1][1]
            assert compute_done.stream == "compute"
            assert not compute_done.done
            start = len(backend.calls)
            replacement = submit(courier, new_index)
            stats = replacement.telemetry()
            assert stats.slot == released
            assert stats.slot_sync_s == 0.125
            assert stats.direct_bytes == ALIGNMENT
            assert backend.calls[start : start + 2] == [
                ("sync", ready[released]),
                ("copy_wait", compute_done),
            ]
            assert not compute_done.done  # The compute fence is queued on the copy stream.
            with pytest.raises(KeyError, match="no prefetched layer"):
                courier.collect(released)
            weight = courier.collect(new_index, "compute")["weight"]
            assert weight.obj is weights[released].obj
            weights.append(weight)
            assert [live.tobytes() for live in weights[released + 1 :]] == payloads[
                released + 1 : new_index + 1
            ]
        assert backend.allocations == depth + 1


def test_courier_slot_capacity_validation() -> None:
    for depth in (0, -1, 2.5, True):
        with pytest.raises(ValueError, match="prefetch_depth"):
            CourierConfig(ALIGNMENT, prefetch_depth=depth)  # type: ignore[arg-type]
    for slots in (0, 1, 2.5, True):
        with pytest.raises(ValueError, match="num_slots"):
            CourierConfig(ALIGNMENT, num_slots=slots)  # type: ignore[arg-type]
    assert CourierConfig(ALIGNMENT).num_slots == 2
    assert CourierConfig(ALIGNMENT, num_slots=5, prefetch_depth=2).num_slots == 5


@pytest.mark.parametrize("mode", ["block", "tensor_pipeline"])
def test_collect_propagates_strict_direct_error_and_releases_slot(
    checkpoint: tuple[Path, int, int, bytes],
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    path, _, _, payload = checkpoint
    direct_fds, opened = mock_direct_descriptors(monkeypatch, path)
    preadv = os.preadv
    fail_direct = True

    def sometimes_unsupported(fd: int, views: list[memoryview], offset: int) -> int:
        if fail_direct and fd in direct_fds:
            raise OSError(errno.EOPNOTSUPP, "mock strict direct failure")
        return preadv(fd, views, offset)

    monkeypatch.setattr(os, "preadv", sometimes_unsupported)
    weights = parse_safetensors(path)
    config = CourierConfig(
        required_slot_bytes(weights),
        direct_io=DirectIOConfig(io_backend="python"),
        mode=mode,  # type: ignore[arg-type]
        device="cpu",
    )
    with Courier(config) as courier:
        courier.prefetch("weights", weights)
        with pytest.raises(OSError, match="mock strict direct failure") as error:
            courier.collect("weights")
        assert error.value.errno == errno.EOPNOTSUPP
        assert opened and all(direct for direct, _ in opened)
        with pytest.raises(KeyError, match="no prefetched layer"):
            courier.collect("weights")
        fail_direct = False
        with courier.prefetch("weights", weights) as transfer:
            assert (
                b"".join(view.tobytes() for view in courier.collect("weights").values()) == payload
            )
            assert transfer.telemetry().fallback_bytes == 0


def test_close_drains_uncollected_jobs_before_releasing_resources(
    checkpoint: tuple[Path, int, int, bytes], monkeypatch: pytest.MonkeyPatch
) -> None:
    path, _, _, _ = checkpoint
    _, opened = mock_direct_descriptors(monkeypatch, path)
    reader = DirectReader.read_spans_into
    read_started, allow_read, close_started = Event(), Event(), Event()
    io_threads: set[Any] = set()
    copy_threads: set[Any] = set()
    backend = TraceBackend()
    backend.copy_hook = lambda: copy_threads.add(current_thread())

    def gated_read(self: DirectReader, spans: Any, target: Any) -> Any:
        io_threads.add(current_thread())
        read_started.set()
        assert allow_read.wait(5)
        return reader(self, spans, target)

    monkeypatch.setattr(DirectReader, "read_spans_into", gated_read)
    weights = parse_safetensors(path)
    bad = TensorSpec(FileRange(path, path.stat().st_size, 1), (1,), "U8")
    config = CourierConfig(
        required_slot_bytes(weights),
        direct_io=DirectIOConfig(io_backend="python"),
        mode="tensor_pipeline",
        device="cpu",
    )
    with Courier(config, backend=backend) as courier, ThreadPoolExecutor(max_workers=1) as closer:

        def close() -> None:
            close_started.set()
            courier.close()

        try:
            first = courier.prefetch("first", weights)
            bad_transfer = courier.prefetch("bad", {"past EOF": bad})
            assert read_started.wait(5)
            closing = closer.submit(close)
            assert close_started.wait(5)
            with pytest.raises(TimeoutError):
                closing.result(timeout=0.05)
        finally:
            allow_read.set()
        closing.result(timeout=5)

    assert io_threads and copy_threads
    assert all(not thread.is_alive() for thread in io_threads | copy_threads)
    assert backend.calls[-1] == ("copy_drain",)
    for view in backend.hosts:
        with pytest.raises(ValueError, match="released memoryview"):
            len(view)
    assert opened
    for _, fd in opened:
        with pytest.raises(OSError) as error:
            os.fstat(fd)
        assert error.value.errno == errno.EBADF
    assert first.telemetry(wait=True).direct_bytes > 0
    for transfer in (first, bad_transfer):
        with pytest.raises(RuntimeError, match="released"):
            transfer.wait()
    with pytest.raises(RuntimeError, match="closed"):
        courier.collect("first")


def save_torch_safetensors(tensors: dict[str, Any], path: Path) -> None:
    """Write a standard safetensors file from CPU tensors without requiring NumPy."""
    dtype_map = {
        "torch.bfloat16": "BF16",
        "torch.float16": "F16",
        "torch.float32": "F32",
        "torch.float8_e4m3fn": "F8_E4M3",
        "torch.uint8": "U8",
    }
    header: dict[str, Any] = {"__metadata__": {"format": "pt"}}
    chunks: list[bytes] = []
    offset = 0
    for name, tensor in tensors.items():
        contig = tensor.detach().cpu().contiguous()
        nbytes = int(contig.numel() * contig.element_size())
        header[name] = {
            "dtype": dtype_map[str(contig.dtype)],
            "shape": list(contig.shape),
            "data_offsets": [offset, offset + nbytes],
        }
        chunks.append(ctypes.string_at(int(contig.data_ptr()), nbytes))
        offset += nbytes
    raw_header = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(len(raw_header).to_bytes(8, "little") + raw_header + b"".join(chunks))


@pytest.mark.parametrize("mode", ["block", "tensor_pipeline"])
@pytest.mark.parametrize("preallocate", [False, True])
@pytest.mark.parametrize("coalesce", [False, True])
def test_live_cuda_courier_nvme_roundtrip(
    tmp_path: Path, mode: str, preallocate: bool, coalesce: bool
) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU is unavailable")
    o_direct = getattr(os, "O_DIRECT", None)
    if o_direct is None:
        pytest.skip("Linux O_DIRECT is unavailable")

    # Build a small 6-layer BF16 + F16 + F32 safetensors file (~12 MiB total; tiny VRAM footprint).
    num_layers = 6
    gen = torch.Generator(device="cpu").manual_seed(2026)
    expected: dict[int, dict[str, Any]] = {}
    flat: dict[str, Any] = {}
    for layer in range(num_layers):
        w_bf16 = torch.randn((256, 256), dtype=torch.bfloat16, generator=gen)
        w_f16 = torch.randn((128, 128), dtype=torch.float16, generator=gen)
        w_norm = torch.randn((256,), dtype=torch.float32, generator=gen)
        expected[layer] = {"qkv": w_bf16, "out": w_f16, "norm": w_norm}
        flat[f"layers.{layer}.qkv"] = w_bf16
        flat[f"layers.{layer}.out"] = w_f16
        flat[f"layers.{layer}.norm"] = w_norm

    shard = tmp_path / "live_cuda_layers.safetensors"
    save_torch_safetensors(flat, shard)
    try:
        fd = os.open(shard, os.O_RDONLY | o_direct)
        try:
            with mmap.mmap(-1, ALIGNMENT) as probe_buf:
                os.preadv(fd, [probe_buf], 0)
        finally:
            os.close(fd)
    except OSError as error:
        if error.errno in {errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP}:
            pytest.skip(f"test filesystem lacks O_DIRECT: {error}")
        raise

    manifest = parse_safetensors(shard)
    layer_specs = [
        {name: manifest[f"layers.{layer}.{name}"] for name in ("qkv", "out", "norm")}
        for layer in range(num_layers)
    ]
    slot_bytes = max(required_slot_bytes(specs, coalesce=coalesce) for specs in layer_specs)

    config = CourierConfig(
        slot_bytes=slot_bytes,
        direct_io=DirectIOConfig(num_workers=2, strict_direct=True, io_backend="python"),
        mode=mode,  # type: ignore[arg-type]
        prefetch_depth=2,
        preallocate_gpu_slots=preallocate,
        device="cuda:0",
        coalesce_reads=coalesce,
        coalesce_max_bytes=64 * ALIGNMENT,
    )
    with Courier(config) as courier:
        transfers = [
            courier.prefetch(0, layer_specs[0]),
            courier.prefetch(1, layer_specs[1]),
        ]
        for layer in range(num_layers):
            if layer + 2 < num_layers:
                transfers.append(courier.prefetch(layer + 2, layer_specs[layer + 2]))
            gpu_weights = courier.collect(layer)
            # Run a real BF16 matmul on the default CUDA compute stream using staged weights.
            acc = gpu_weights["qkv"] @ gpu_weights["qkv"].transpose(0, 1)
            assert torch.isfinite(acc).all().item()
            for name, ref in expected[layer].items():
                got = gpu_weights[name].cpu()
                assert got.dtype == ref.dtype
                assert got.shape == ref.shape
                assert torch.equal(got.view(torch.uint8), ref.view(torch.uint8))
            stats = transfers[layer].telemetry(wait=True)
            assert stats.fallback_bytes == 0
            assert stats.direct_bytes == stats.logical_bytes
            assert stats.h2d_gpu_ms is not None and stats.h2d_gpu_ms > 0.0
            courier.release(layer)
    torch.cuda.synchronize()


def test_courier_enforces_host_and_device_staging_budgets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import inferssd.diffusion.courier as courier_mod
    from inferssd.diffusion import check_staging_budget
    from inferssd.strategy.inputs import GPUState, RuntimeFacts

    # F2 (CPU): two concurrently live 1 MiB layers need 2*(host_slot + dst_bytearray) > 4 MiB.
    # A 3 MiB host budget fits 1 destination + 2 staging slots, NOT 2 live destinations.
    one_dest_cpu_facts = RuntimeFacts(
        cpus=(0, 1),
        gpus=(),
        available_bytes=3 * MIB,
        memory_budget_bytes=3 * MIB,
    )
    cpu_cfg = CourierConfig(
        slot_bytes=1 * MIB,
        num_slots=2,
        device="cpu",
        direct_io=DirectIOConfig(io_backend="python"),
    )
    with pytest.raises(MemoryError, match="host staging"):
        check_staging_budget(cpu_cfg, runtime_facts=one_dest_cpu_facts)
    with pytest.raises(MemoryError, match="host staging"):
        Courier(cpu_cfg, runtime_facts=one_dest_cpu_facts)

    # F2 (CUDA on-demand): preallocate_gpu_slots=False still allows 2 concurrently live
    # 1 MiB layers (active + lookahead), so a 1.5 MiB VRAM budget must be rejected.
    one_dest_gpu_facts = RuntimeFacts(
        cpus=(0, 1),
        gpus=(GPUState("GPU-0", free_bytes=1536 * 1024, processes=0, backend="CUDA"),),
        available_bytes=64 * MIB,
        memory_budget_bytes=64 * MIB,
        cuda_uuids=("GPU-0",),
    )
    ondemand_gpu_cfg = CourierConfig(
        slot_bytes=1 * MIB,
        num_slots=2,
        preallocate_gpu_slots=False,
        device="cuda:0",
        direct_io=DirectIOConfig(io_backend="python"),
    )
    with pytest.raises(MemoryError, match="device staging"):
        check_staging_budget(ondemand_gpu_cfg, runtime_facts=one_dest_gpu_facts)

    # F3 (reordered management GPU readings & nonzero resolved stream device):
    # Management lists GPU-B then GPU-A, while native CUDA order is GPU-A (cuda:0), GPU-B (cuda:1).
    reordered = RuntimeFacts(
        cpus=(0, 1),
        gpus=(
            GPUState("GPU-B", free_bytes=1536 * 1024, processes=0, backend="CUDA"),
            GPUState("GPU-A", free_bytes=16 * MIB, processes=0, backend="CUDA"),
        ),
        available_bytes=64 * MIB,
        memory_budget_bytes=64 * MIB,
        cuda_uuids=("GPU-A", "GPU-B"),
    )

    class _StreamOnCuda1(CPUBackend):
        def device_index(self) -> int:
            return 1

    # On cuda:0 (GPU-A, 16 MiB free), 2 MiB fits; on cuda:1 (GPU-B, 1.5 MiB free), 2 MiB fails.
    ok_cuda0 = check_staging_budget(ondemand_gpu_cfg, runtime_facts=reordered)
    assert ok_cuda0.device_staging_bytes == 2 * MIB
    assert ok_cuda0.device_budget_bytes == 16 * MIB
    default_cuda_cfg = CourierConfig(
        slot_bytes=1 * MIB,
        num_slots=2,
        device="cuda",
        direct_io=DirectIOConfig(io_backend="python"),
    )
    with pytest.raises(MemoryError, match="cuda:1"):
        check_staging_budget(default_cuda_cfg, backend=_StreamOnCuda1(), runtime_facts=reordered)

    # F3 (unavailable runtime facts): enforcement surfaces RuntimeError instead of skipping.
    def _boom(**kwargs: Any) -> RuntimeFacts:
        raise OSError("proc unavailable")

    monkeypatch.setattr(courier_mod, "read_runtime", _boom)
    with pytest.raises(RuntimeError, match="cannot establish diffusion host memory budget"):
        check_staging_budget(cpu_cfg)

    missing_gpu = RuntimeFacts(
        cpus=(0, 1),
        gpus=None,
        available_bytes=64 * MIB,
        memory_budget_bytes=64 * MIB,
    )
    with pytest.raises(RuntimeError, match="cannot establish diffusion device memory budget"):
        check_staging_budget(ondemand_gpu_cfg, runtime_facts=missing_gpu)

    # Succeeds and records exact StagingBudget when host and device budgets suffice.
    # Stub DirectReader so constructor budget enforcement runs on Windows without os.preadv.
    class _StubDirectReader:
        active_backend = "stub:direct"

        def __init__(self, config: DirectIOConfig) -> None:
            self.config = config

        def __enter__(self) -> _StubDirectReader:
            return self

        def __exit__(self, *_: object) -> None:
            self.close()

        def close(self) -> None:
            pass

    monkeypatch.setattr(courier_mod, "DirectReader", _StubDirectReader)
    ample = RuntimeFacts(
        cpus=(0, 1),
        gpus=(GPUState("GPU-0", free_bytes=16 * MIB, processes=0, backend="CUDA"),),
        available_bytes=64 * MIB,
        memory_budget_bytes=64 * MIB,
        cuda_uuids=("GPU-0",),
    )
    with Courier(cpu_cfg, runtime_facts=ample) as courier:
        assert courier.staging_budget.host_staging_bytes >= 4 * MIB
        assert courier.staging_budget.device_staging_bytes == 0


def test_shared_linux_cgroup_scope_contract(tmp_path: Path) -> None:
    from inferssd.platform.resources import (
        inspect_linux_cgroup_scope,
        systemd_memory_scope_command,
    )

    assert systemd_memory_scope_command(1024, uid=1000, unit="test.scope") == [
        "systemd-run",
        "--user",
        "--scope",
        "--quiet",
        "--unit=test.scope",
        "-p",
        "MemoryMax=1024",
        "-p",
        "MemorySwapMax=0",
    ]
    assert "--user" not in systemd_memory_scope_command(1024, uid=0)

    mount = tmp_path / "cgroup"
    parent = mount / "user.slice"
    leaf = parent / "worker.scope"
    leaf.mkdir(parents=True)
    proc_cg = tmp_path / "proc_cgroup"
    proc_cg.write_text("0::/user.slice/worker.scope\n")

    budget = 1024 * 1024
    (parent / "memory.max").write_text("max\n")
    (parent / "memory.swap.max").write_text("max\n")
    (parent / "memory.events").write_text("oom 0\noom_kill 0\n")
    (leaf / "memory.max").write_text(f"{budget}\n")
    (leaf / "memory.swap.max").write_text("0\n")
    (leaf / "memory.current").write_text("4096\n")
    (leaf / "memory.events").write_text("oom 0\noom_kill 0\n")

    # Missing memory.peak must fail verification.
    with pytest.raises(RuntimeError, match="hard memory budget and zero swap"):
        inspect_linux_cgroup_scope(budget, mount=mount, proc_cgroup_path=proc_cg)

    (leaf / "memory.peak").write_text("8192\n")

    # Missing ancestor OOM counters must fail verification.
    (parent / "memory.events").write_text("low 0\n")
    with pytest.raises(RuntimeError, match="ancestor OOM counters unavailable"):
        inspect_linux_cgroup_scope(budget, mount=mount, proc_cgroup_path=proc_cg)

    (parent / "memory.events").write_text("oom 0\noom_kill 0\n")
    baseline = inspect_linux_cgroup_scope(budget, mount=mount, proc_cgroup_path=proc_cg)
    assert baseline["scope"] == str(leaf)
    assert baseline["oom_deltas"] == {}

    # Ancestor OOM kill triggers failure by default and reports deltas when allow_oom_change=True.
    (parent / "memory.events").write_text("oom 1\noom_kill 1\n")
    with pytest.raises(RuntimeError, match="resource OOM counters changed"):
        inspect_linux_cgroup_scope(budget, mount=mount, proc_cgroup_path=proc_cg, baseline=baseline)
    observed = inspect_linux_cgroup_scope(
        budget,
        mount=mount,
        proc_cgroup_path=proc_cg,
        baseline=baseline,
        allow_oom_change=True,
    )
    assert observed["oom_deltas"][str(parent)]["oom_kill"] == 1


def test_ondemand_delayed_consumer_bounds_live_destinations_to_num_slots(
    checkpoint: tuple[Path, int, int, bytes],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F2: On-demand record_stream destinations stay charged until consumer compute completes."""
    from inferssd.strategy.inputs import GPUState, RuntimeFacts

    path, _, _, _ = checkpoint
    mock_direct_descriptors(monkeypatch, path)
    weights = parse_safetensors(path)
    slot_bytes = required_slot_bytes(weights, coalesce=True)

    # Simulate a CUDA allocator where handed-off tensors stay live until their own transfer's
    # compute_done event is synchronized on the host (matching PyTorch record_stream semantics).
    live_bytes = 0
    peak_live_bytes = 0
    layer_bytes = sum(spec.source.nbytes for spec in weights.values())
    tensor_sizes: dict[int, int] = {}
    pending_for_stream: dict[Any, list[int]] = {}

    class _DelayedEvent:
        def __init__(self, tracked_sizes: list[int]) -> None:
            self._sizes = tracked_sizes
            self._synced = False

        def synchronize(self) -> None:
            nonlocal live_bytes
            if not self._synced:
                self._synced = True
                live_bytes -= sum(self._sizes)
                self._sizes.clear()

        def query(self) -> bool:
            return self._synced

        def elapsed_time(self, end: Any) -> float:
            return 0.0

    class _DelayedOnDemandCUDABackend(CPUBackend):
        def device_index(self) -> int:
            return 0

        def is_unified_memory(self) -> bool:
            return False

        def allocate_device(self, size: int) -> memoryview:
            nonlocal live_bytes, peak_live_bytes
            live_bytes += size
            peak_live_bytes = max(peak_live_bytes, live_bytes)
            return super().allocate_device(size)

        def tensor_view(
            self, buffer: memoryview, offset: int, spec: TensorSpec, dtype: str
        ) -> memoryview:
            view = super().tensor_view(buffer, offset, spec, dtype)
            tensor_sizes[id(view)] = spec.source.nbytes
            return view

        def handoff(self, stream: Any, event: Any, tensors: Mapping[str, Any]) -> None:
            super().handoff(stream, event, tensors)
            # Bind ONLY this transfer's handed-off allocations to the upcoming compute fence.
            owned = pending_for_stream.setdefault(stream, [])
            for view in tensors.values():
                size = tensor_sizes.pop(id(view), 0)
                if size:
                    owned.append(size)

        def record(self, stream: Any = None, *, timing: bool = False) -> Any:
            if stream is not None:
                owned = pending_for_stream.pop(stream, [])
                return _DelayedEvent(owned)
            return super().record(stream, timing=timing)

    facts = RuntimeFacts(
        cpus=(0, 1),
        gpus=(GPUState("GPU-0", free_bytes=2 * slot_bytes, processes=0, backend="CUDA"),),
        available_bytes=64 * MIB,
        memory_budget_bytes=64 * MIB,
        cuda_uuids=("GPU-0",),
    )
    cfg = CourierConfig(
        slot_bytes=slot_bytes,
        num_slots=2,
        preallocate_gpu_slots=False,
        device="cuda:0",
        background_thread=False,
        direct_io=DirectIOConfig(io_backend="python"),
    )
    backend = _DelayedOnDemandCUDABackend()
    with Courier(cfg, backend=backend, runtime_facts=facts) as courier:
        t0 = courier.prefetch("layer0", weights)
        t1 = courier.prefetch("layer1", weights)
        assert live_bytes == 2 * layer_bytes
        t0.wait(compute_stream="consumer-stream")
        t0.release()
        # Cycling layer2 into slot 0 must synchronize layer0's compute_done (freeing ONLY
        # layer0 while keeping layer1 live) before allocating layer2's destination.
        t2 = courier.prefetch("layer2", weights)
        assert live_bytes == 2 * layer_bytes
        t1.wait(compute_stream="consumer-stream")
        t1.release()
        t2.wait(compute_stream="consumer-stream")
        t2.release()

    assert live_bytes == 0
    assert peak_live_bytes == 2 * layer_bytes
    assert peak_live_bytes <= 2 * slot_bytes


def test_unified_vs_discrete_cuda_admission_against_same_host_budget() -> None:
    """F4: Unified CUDA (e.g. GB10) charges host + CUDA destinations against host memory."""
    import json

    from inferssd.diffusion import check_staging_budget
    from inferssd.machine.characteristics import validate as validate_characteristics
    from inferssd.strategy.inputs import GPUState, RuntimeFacts

    fixtures = Path(__file__).resolve().parent / "fixtures" / "machine"
    gb10 = validate_characteristics(json.loads((fixtures / "linux-arm-gb10.json").read_text()))
    rtx5090 = validate_characteristics(
        json.loads((fixtures / "linux-x86-rtx5090.json").read_text())
    )

    gb10_uuid = gb10["gpus"][0]["uuid"]
    rtx_uuid = rtx5090["gpus"][0]["uuid"]
    cfg = CourierConfig(
        slot_bytes=1 * MIB,
        num_slots=2,
        preallocate_gpu_slots=True,
        device="cuda:0",
        direct_io=DirectIOConfig(io_backend="python"),
    )

    # Tight 3 MiB host budget + 4 MiB VRAM:
    # 2 preallocated 1 MiB slots need ~2.01 MiB host + 2.0 MiB device (~4.01 MiB combined).
    unified_facts = RuntimeFacts(
        cpus=(0, 1),
        gpus=(GPUState(gb10_uuid, free_bytes=4 * MIB, processes=0, backend="CUDA"),),
        available_bytes=3 * MIB,
        memory_budget_bytes=3 * MIB,
        cuda_uuids=(gb10_uuid,),
    )
    with pytest.raises(MemoryError, match="unified host\\+CUDA pool"):
        check_staging_budget(cfg, runtime_facts=unified_facts, characteristics=gb10)

    discrete_facts = RuntimeFacts(
        cpus=(0, 1),
        gpus=(GPUState(rtx_uuid, free_bytes=4 * MIB, processes=0, backend="CUDA"),),
        available_bytes=3 * MIB,
        memory_budget_bytes=3 * MIB,
        cuda_uuids=(rtx_uuid,),
    )
    budget = check_staging_budget(cfg, runtime_facts=discrete_facts, characteristics=rtx5090)
    assert budget.unified_memory is False
    assert budget.host_staging_bytes <= 3 * MIB
    assert budget.device_staging_bytes == 2 * MIB


def test_direct_isolated_read_window_and_explicit_native_ring_depth(
    checkpoint: tuple[Path, int, int, bytes],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F1: Direct isolated_read derives a 1-wave window and NativeIOBackend requires ring_depth."""
    from inferssd.diffusion import DEFAULT_REQUEST_BYTES, DEFAULT_RING_DEPTH, NativeIOBackend
    from inferssd.diffusion.command import isolated_read

    path, _, _, _ = checkpoint
    mock_direct_descriptors(monkeypatch, path)
    result = isolated_read(path, DirectIOConfig(io_backend="python"))
    assert result["window_bytes"] == DEFAULT_REQUEST_BYTES * DEFAULT_RING_DEPTH

    with pytest.raises(TypeError):
        NativeIOBackend("/nonexistent.so")  # type: ignore[call-arg]


def test_effective_alignment_512_admission_matches_allocated_buffers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F6 (512-byte sector config): effective 4096 alignment prevents admission undercharging."""
    import inferssd.diffusion.courier as courier_mod
    from inferssd.diffusion import check_staging_budget
    from inferssd.strategy.inputs import RuntimeFacts

    direct_cfg = DirectIOConfig(alignment_bytes=512, io_backend="python")
    assert direct_cfg.effective_alignment_bytes == ALIGNMENT
    with pytest.raises(ValueError, match="4096"):
        DirectIOConfig(alignment_bytes=512, chunk_bytes=512, io_backend="python")

    cfg = CourierConfig(
        slot_bytes=4096,
        num_slots=2,
        device="cpu",
        direct_io=direct_cfg,
    )
    # Actual requested host+CPU destination buffers: 2 * ((4096 + 4095) + 4096) = 24,574 bytes.
    under_budget = RuntimeFacts(
        cpus=(0, 1), gpus=(), available_bytes=20_000, memory_budget_bytes=20_000
    )
    with pytest.raises(MemoryError, match="diffusion host staging"):
        check_staging_budget(cfg, runtime_facts=under_budget)

    ample = RuntimeFacts(cpus=(0, 1), gpus=(), available_bytes=32_768, memory_budget_bytes=32_768)
    budget = check_staging_budget(cfg, runtime_facts=ample)
    assert budget.host_staging_bytes >= 24_574

    requested_host_bytes = 0

    class _CountingCPUBackend(CPUBackend):
        def allocate_host(self, size: int) -> Any:
            nonlocal requested_host_bytes
            requested_host_bytes += size
            return super().allocate_host(size)

    class _StubDirectReader:
        active_backend = "stub:direct"

        def __init__(self, config: DirectIOConfig) -> None:
            self.config = config

        def __enter__(self) -> _StubDirectReader:
            return self

        def __exit__(self, *_: object) -> None:
            pass

        def close(self) -> None:
            pass

    monkeypatch.setattr(courier_mod, "DirectReader", _StubDirectReader)
    with Courier(cfg, backend=_CountingCPUBackend(), runtime_facts=ample) as courier:
        assert requested_host_bytes + 2 * 4096 == 24_574
        assert courier.staging_budget.host_staging_bytes >= requested_host_bytes + 2 * 4096


@pytest.mark.parametrize("coalesce_reads", [True, False])
def test_alignment_8192_sizing_planning_and_staging_both_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    coalesce_reads: bool,
) -> None:
    """F6 (8192-byte drive alignment): sizing, allocation, and reads agree in both modes."""
    import ctypes

    import inferssd.diffusion.direct_reader as dr_mod
    from inferssd.diffusion import (
        FileRange,
        NativeCompletion,
        NativeFileIdentity,
        NativeReadRequest,
    )
    from inferssd.strategy.inputs import RuntimeFacts

    align = 8192
    raw_file = bytes((i * 29 + 3) % 251 for i in range(2 * align))
    shard = tmp_path / "aligned8k.bin"
    shard.write_bytes(raw_file)
    spec = TensorSpec(FileRange(shard, 32, 500), (500,), "U8")
    weights = {"w": spec}

    assert required_slot_bytes(weights, coalesce=coalesce_reads, alignment=align) == align

    submitted: list[NativeReadRequest] = []

    class _RecordingNativeBackend:
        backend_name = "stub_8k"
        library_path = "/stub/libinferssd_io"

        def __init__(self, path: str, *, ring_depth: int) -> None:
            self._files: dict[int, bytes] = {}
            self._next_fd = 10

        def open_direct(self, path: Any) -> int:
            fd = self._next_fd
            self._next_fd += 1
            self._files[fd] = Path(path).read_bytes()
            return fd

        def open_buffered(self, path: Any) -> int:
            return self.open_direct(path)

        def close_fd(self, fd: int) -> None:
            self._files.pop(fd, None)

        def close_ring(self) -> None:
            pass

        def file_identity(self, fd: int) -> NativeFileIdentity:
            return NativeFileIdentity(1, fd, 0, len(self._files[fd]), 0, 0)

        def read_batch(self, requests: Sequence[NativeReadRequest]) -> list[NativeCompletion]:
            completions: list[NativeCompletion] = []
            for req in requests:
                submitted.append(req)
                assert req.offset % align == 0
                assert req.nbytes % align == 0
                assert req.dst_addr % align == 0
                data = self._files[req.fd][req.offset : req.offset + req.nbytes]
                ctypes.memmove(req.dst_addr, data, len(data))
                completions.append(NativeCompletion(req.user_data, len(data), 0))
            return completions

    monkeypatch.setattr(dr_mod, "discover_native_io_library", lambda explicit=None: "/stub/io.so")
    monkeypatch.setattr(dr_mod, "NativeIOBackend", _RecordingNativeBackend)

    slot_bytes = required_slot_bytes(weights, coalesce=coalesce_reads, alignment=align)
    cfg = CourierConfig(
        slot_bytes=slot_bytes,
        num_slots=2,
        device="cpu",
        background_thread=False,
        coalesce_reads=coalesce_reads,
        direct_io=DirectIOConfig(alignment_bytes=align, chunk_bytes=align, io_backend="native"),
    )
    facts = RuntimeFacts(
        cpus=(0, 1), gpus=(), available_bytes=64 * MIB, memory_budget_bytes=64 * MIB
    )
    with Courier(cfg, runtime_facts=facts) as courier:
        transfer = courier.prefetch("layer0", weights)
        got = transfer.wait()
        assert bytes(got["w"]) == raw_file[32:532]
        transfer.release()

    assert len(submitted) == 1
    assert submitted[0].offset == 0
    assert submitted[0].nbytes == align


def test_unified_cuda_free_bytes_none_capacity_contract() -> None:
    """F7: Unified CUDA with free_bytes=None follows estimate.py; discrete/ambiguous fail closed."""
    import copy
    import json

    from inferssd.diffusion import check_staging_budget
    from inferssd.machine.characteristics import validate as validate_characteristics
    from inferssd.strategy.inputs import GPUState, RuntimeFacts

    fixtures = Path(__file__).resolve().parent / "fixtures" / "machine"
    gb10 = validate_characteristics(json.loads((fixtures / "linux-arm-gb10.json").read_text()))
    rtx5090 = validate_characteristics(
        json.loads((fixtures / "linux-x86-rtx5090.json").read_text())
    )
    gb10_uuid = gb10["gpus"][0]["uuid"]
    rtx_uuid = rtx5090["gpus"][0]["uuid"]

    cfg = CourierConfig(
        slot_bytes=1 * MIB,
        num_slots=2,
        preallocate_gpu_slots=True,
        device="cuda:0",
        direct_io=DirectIOConfig(io_backend="python"),
    )

    # 1. Positively identified GB10 with free_bytes=None and 64 GiB host room succeeds.
    gb10_ample = RuntimeFacts(
        cpus=tuple(range(20)),
        gpus=(GPUState(gb10_uuid, free_bytes=None, processes=0, backend="CUDA"),),
        available_bytes=64 * 1024 * MIB,
        memory_budget_bytes=64 * 1024 * MIB,
    )
    budget = check_staging_budget(cfg, runtime_facts=gb10_ample, characteristics=gb10)
    assert budget.unified_memory is True
    assert budget.host_staging_bytes == 4_202_496
    assert budget.device_staging_bytes == 2 * MIB
    assert budget.device_budget_bytes is not None and budget.device_budget_bytes >= 2 * MIB

    # 2. Insufficient shared host room with free_bytes=None raises MemoryError.
    gb10_tight = RuntimeFacts(
        cpus=tuple(range(20)),
        gpus=(GPUState(gb10_uuid, free_bytes=None, processes=0, backend="CUDA"),),
        available_bytes=3 * MIB,
        memory_budget_bytes=3 * MIB,
    )
    with pytest.raises(MemoryError, match="unified host\\+CUDA pool"):
        check_staging_budget(cfg, runtime_facts=gb10_tight, characteristics=gb10)

    # 3. Reported device limit + reserve tighter than host room is enforced with free_bytes=None.
    gb10_small_vram = copy.deepcopy(gb10)
    gb10_small_vram["gpus"][0]["vram_total_bytes"] = 3 * MIB
    cfg_reserved = CourierConfig(
        slot_bytes=1 * MIB,
        num_slots=2,
        device="cuda:0",
        device_reserve_bytes=2 * MIB,
        direct_io=DirectIOConfig(io_backend="python"),
    )
    with pytest.raises(MemoryError, match="diffusion device staging"):
        check_staging_budget(
            cfg_reserved, runtime_facts=gb10_ample, characteristics=gb10_small_vram
        )

    # 4. Discrete CUDA with free_bytes=None still fails closed with RuntimeError.
    rtx_unknown = RuntimeFacts(
        cpus=(0, 1),
        gpus=(GPUState(rtx_uuid, free_bytes=None, processes=0, backend="CUDA"),),
        available_bytes=64 * 1024 * MIB,
        memory_budget_bytes=64 * 1024 * MIB,
        cuda_uuids=(rtx_uuid,),
    )
    with pytest.raises(RuntimeError, match="free VRAM is unavailable"):
        check_staging_budget(cfg, runtime_facts=rtx_unknown, characteristics=rtx5090)

    # 5. Missing GPU facts or ambiguous multi-GPU mapping stay fail-closed even on unified profile.
    missing_gpus = RuntimeFacts(
        cpus=tuple(range(20)),
        gpus=None,
        available_bytes=64 * 1024 * MIB,
        memory_budget_bytes=64 * 1024 * MIB,
    )
    with pytest.raises(RuntimeError, match="GPU runtime facts are unavailable"):
        check_staging_budget(cfg, runtime_facts=missing_gpus, characteristics=gb10)

    ambiguous_gpus = RuntimeFacts(
        cpus=tuple(range(20)),
        gpus=(
            GPUState(gb10_uuid, free_bytes=None, processes=0, backend="CUDA"),
            GPUState("GPU-OTHER", free_bytes=None, processes=0, backend="CUDA"),
        ),
        available_bytes=64 * 1024 * MIB,
        memory_budget_bytes=64 * 1024 * MIB,
        cuda_uuids=None,
    )
    with pytest.raises(RuntimeError, match="without RuntimeFacts.cuda_uuids"):
        check_staging_budget(cfg, runtime_facts=ambiguous_gpus, characteristics=gb10)
