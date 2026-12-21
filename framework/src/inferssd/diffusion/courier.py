"""Stage file-backed weights ahead of compute on a private CUDA stream.

Adapted from github.com/samuelyeung03/ssdiffuse (Copyright 2026 Samuel Man Hin Yeung,
Apache License 2.0) for InferSSD with Python 3.9+ compatibility, coalesced read-span
staging, and native direct-I/O ring integration.
"""

from __future__ import annotations

import ctypes
import importlib
import math
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, replace
from time import perf_counter
from types import MappingProxyType
from typing import Any, Optional, Protocol, Union

from inferssd.machine.characteristics import GPU, Characteristics
from inferssd.strategy.inputs import GPUState, RuntimeFacts, read_runtime

from .config import (
    ALIGNMENT,
    CourierConfig,
    ReadStats,
    StagingBudget,
    TelemetrySummary,
    effective_alignment,
)
from .direct_reader import (
    DirectReader,
    ReadSpan,
    TensorSpec,
    align_up,
    buffer_skew,
    plan_direct_spans,
)

_GPU_ALIGN = 16

_DTYPES: dict[str, tuple[str, int]] = {
    "BOOL": ("bool", 1),
    "U8": ("uint8", 1),
    "I8": ("int8", 1),
    "U16": ("uint16", 2),
    "I16": ("int16", 2),
    "U32": ("uint32", 4),
    "I32": ("int32", 4),
    "U64": ("uint64", 8),
    "I64": ("int64", 8),
    "F8_E4M3": ("float8_e4m3fn", 1),
    "F8_E5M2": ("float8_e5m2", 1),
    "F16": ("float16", 2),
    "BF16": ("bfloat16", 2),
    "F32": ("float32", 4),
    "F64": ("float64", 8),
    "C64": ("complex64", 8),
    "C128": ("complex128", 16),
}
_DTYPES.update({name: (name, size) for name, size in list(_DTYPES.values())})


def required_slot_bytes(
    weights: Mapping[str, TensorSpec],
    *,
    coalesce: bool = False,
    max_span_bytes: Optional[int] = None,
    alignment: int = ALIGNMENT,
) -> int:
    """Return the slot capacity needed for a layer's aligned host and device buffers."""
    align = effective_alignment(alignment)
    if not coalesce:
        return sum(spec.source.span_for(align) for spec in weights.values())
    spans = plan_direct_spans(weights, max_span_bytes=max_span_bytes, alignment=align)
    host_bytes = max((span.slot_offset + span.span_bytes for span in spans), default=0)
    gpu_bytes = sum(align_up(spec.source.nbytes, _GPU_ALIGN) for spec in weights.values())
    return max(host_bytes, gpu_bytes)


class Event(Protocol):
    def synchronize(self) -> None: ...

    def query(self) -> bool: ...

    def elapsed_time(self, end: Event) -> float: ...


@dataclass
class HostBuffer:
    owner: Any
    raw: memoryview


class CourierBackend(Protocol):
    """Operations required by the courier, including stream and buffer lifetimes."""

    timed_copies: bool

    def copy_scope(self) -> AbstractContextManager[Any]: ...

    def allocate_host(self, size: int) -> HostBuffer: ...

    def allocate_device(self, size: int) -> Any: ...

    def dtype(self, name: str) -> Any: ...

    def tensor_view(self, buffer: Any, offset: int, spec: TensorSpec, dtype: Any) -> Any: ...

    def copy(self, target: Any, host: HostBuffer, offset: int, size: int) -> None: ...

    def record(self, stream: Any = None, *, timing: bool = False) -> Event: ...

    def wait_to_copy(self, event: Event) -> None: ...

    def synchronize_copy(self) -> None: ...

    def consumer_stream(self, stream: Any) -> Any: ...

    def handoff(self, stream: Any, event: Event, tensors: Mapping[str, Any]) -> None: ...


class _CPUEvent:
    def synchronize(self) -> None:
        pass

    def query(self) -> bool:
        return True

    def elapsed_time(self, end: Event) -> float:
        raise RuntimeError("CPU copies have no CUDA event timing")


class CPUBackend:
    """Synchronous byte copies with no PyTorch dependency."""

    timed_copies = False

    def device_index(self) -> Optional[int]:
        return None

    def copy_scope(self) -> AbstractContextManager[Any]:
        return nullcontext()

    def allocate_host(self, size: int) -> HostBuffer:
        owner = bytearray(size)
        return HostBuffer(owner, memoryview(owner))

    def allocate_device(self, size: int) -> memoryview:
        return memoryview(bytearray(size))

    def dtype(self, name: str) -> str:
        return name

    def tensor_view(
        self, buffer: memoryview, offset: int, spec: TensorSpec, dtype: str
    ) -> memoryview:
        return buffer[offset : offset + spec.source.nbytes].toreadonly()

    def copy(self, target: memoryview, host: HostBuffer, offset: int, size: int) -> None:
        target[:] = host.raw[offset : offset + size]

    def record(self, stream: Any = None, *, timing: bool = False) -> Event:
        return _CPUEvent()

    def wait_to_copy(self, event: Event) -> None:
        event.synchronize()

    def synchronize_copy(self) -> None:
        pass

    def consumer_stream(self, stream: Any) -> Any:
        return stream

    def handoff(self, stream: Any, event: Event, tensors: Mapping[str, Any]) -> None:
        event.synchronize()


class _TorchBackend:
    timed_copies = True

    def __init__(self, torch: Any, device: str) -> None:
        self._torch = torch
        self._device = torch.device(device)
        self._stream = torch.cuda.Stream(device=self._device)
        self._device = self._stream.device

    def device_index(self) -> Optional[int]:
        return int(self._device.index)

    def is_unified_memory(self) -> bool:
        props = self._torch.cuda.get_device_properties(self._device)
        return bool(getattr(props, "is_integrated", False))

    @contextmanager
    def copy_scope(self) -> Iterator[None]:
        torch = self._torch
        with torch.inference_mode(False), torch.no_grad(), torch.cuda.stream(self._stream):
            yield

    def allocate_host(self, size: int) -> HostBuffer:
        owner = self._torch.empty(size, dtype=self._torch.uint8, device="cpu", pin_memory=True)
        # Export the pinned allocation without requiring NumPy. HostBuffer owns the tensor.
        raw = (ctypes.c_ubyte * size).from_address(owner.data_ptr())
        return HostBuffer(owner, memoryview(raw).cast("B"))

    def allocate_device(self, size: int) -> Any:
        return self._torch.empty(size, dtype=self._torch.uint8, device=self._device)

    def dtype(self, name: str) -> Any:
        dtype = getattr(self._torch, name, None)
        if not isinstance(dtype, self._torch.dtype):
            raise ValueError(f"this PyTorch build does not support {name!r}")
        return dtype

    def tensor_view(self, buffer: Any, offset: int, spec: TensorSpec, dtype: Any) -> Any:
        return buffer[offset : offset + spec.source.nbytes].view(dtype).view(spec.shape)

    def copy(self, target: Any, host: HostBuffer, offset: int, size: int) -> None:
        target.copy_(host.owner[offset : offset + size], non_blocking=True)

    def record(self, stream: Any = None, *, timing: bool = False) -> Event:
        event: Event = self._torch.cuda.Event(enable_timing=timing)
        event_obj: Any = event
        event_obj.record(self._stream if stream is None else stream)
        return event

    def wait_to_copy(self, event: Event) -> None:
        self._stream.wait_event(event)

    def synchronize_copy(self) -> None:
        self._stream.synchronize()

    def consumer_stream(self, stream: Any) -> Any:
        if stream is None:
            return self._torch.cuda.current_stream(self._device)
        if stream.device != self._device:
            raise ValueError("compute stream must be on the courier's CUDA device")
        return stream

    def handoff(self, stream: Any, event: Event, tensors: Mapping[str, Any]) -> None:
        stream.wait_event(event)
        for tensor in tensors.values():
            tensor.record_stream(stream)


def _select_backend(device: str) -> CourierBackend:
    if device == "cpu":
        return CPUBackend()
    torch: Any = None
    try:
        torch = importlib.import_module("torch")
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
    if torch is not None and torch.cuda.is_available():
        return _TorchBackend(torch, "cuda" if device == "auto" else device)
    if device == "auto":
        return CPUBackend()
    raise RuntimeError("CUDA was requested but is unavailable")


@dataclass
class _Slot:
    host: HostBuffer
    base: int
    gpu: Any = None
    copy_done: Optional[Event] = None
    compute_done: Optional[Event] = None
    transfer: Optional[LayerTransfer] = None


@dataclass(frozen=True)
class _Window:
    name: str
    spec: TensorSpec
    dtype: Any
    host_offset: int
    device_offset: int


@dataclass
class _StagedLayer:
    tensors: dict[str, Any]
    summary: TelemetrySummary
    ready: Event
    timings: list[tuple[Event, Event]]


class LayerTransfer:
    """A pending or borrowed layer. Queue all consumers on one stream, then release it."""

    def __init__(
        self,
        courier: Courier,
        slot: _Slot,
        layer_id: Union[str, int],
        pending: Future[_StagedLayer],
    ) -> None:
        self.layer_id = layer_id
        self._courier: Optional[Courier] = courier
        self._slot: Optional[_Slot] = slot
        self._pending: Optional[Future[_StagedLayer]] = pending
        self._staged: Optional[_StagedLayer] = None
        self._acquired = False
        self._stream: Any = None

    def _result(self) -> _StagedLayer:
        pending = self._pending
        if pending is not None:
            # An interruption while waiting leaves the still-running slot reserved.
            wait((pending,))
            try:
                self._staged = pending.result()
            except BaseException:
                self._detach()
                raise
            self._pending = None
        if self._staged is None:
            raise RuntimeError("layer transfer is released")
        return self._staged

    def wait(self, compute_stream: Any = None) -> Mapping[str, Any]:
        """Wait for staging, then make the weights ready on the consumer stream."""
        courier = self._courier
        if courier is None or courier._closed:
            raise RuntimeError("layer transfer is released")
        staged = self._result()
        backend = courier._backend
        stream = backend.consumer_stream(compute_stream)
        if self._acquired:
            if stream != self._stream:
                raise RuntimeError("layer transfer already belongs to another compute stream")
        else:
            backend.handoff(stream, staged.ready, staged.tensors)
            self._stream = stream
            self._acquired = True
        return MappingProxyType(staged.tensors)

    def telemetry(self, *, wait: bool = False) -> TelemetrySummary:
        """Return layer counters and completed GPU copy time, when available."""
        staged = self._result()
        if not staged.timings:
            return staged.summary
        if wait:
            staged.ready.synchronize()
        elif not staged.ready.query():
            return staged.summary
        gpu_ms = sum(start.elapsed_time(end) for start, end in staged.timings)
        staged.summary = replace(staged.summary, h2d_gpu_ms=gpu_ms)
        staged.timings.clear()
        return staged.summary

    def release(self) -> None:
        """Return the slot after queuing all compute that reads its weights."""
        courier = self._courier
        if courier is None:
            return
        self._result()
        slot = self._slot
        assert slot is not None
        if self._acquired:
            # Record compute completion for both preallocated and on-demand destinations
            # so slot reuse waits until record_stream storage is actually reusable.
            slot.compute_done = courier._backend.record(self._stream)
        self._detach()

    def _detach(self) -> None:
        if self._slot is not None:
            self._slot.transfer = None
        if self._staged is not None:
            self._staged.tensors.clear()
        self._pending = None
        self._slot = None
        self._courier = None
        self._stream = None

    def _discard_on_close(self) -> None:
        # The executor has drained. A failed, uncollected job has no weights to release.
        try:
            if self._pending is None or self._pending.exception() is None:
                self.release()
        finally:
            if self._slot is not None:
                self._detach()

    def __enter__(self) -> LayerTransfer:
        return self

    def __exit__(self, *_: object) -> None:
        self.release()


def _resolve_cuda_index(config: CourierConfig, backend: Optional[CourierBackend]) -> Optional[int]:
    """Return the resolved native CUDA ordinal for allocation, or None for CPU."""
    if backend is not None:
        device_index_fn = getattr(backend, "device_index", None)
        if callable(device_index_fn):
            idx = device_index_fn()
            return None if idx is None else int(idx)
        if isinstance(backend, CPUBackend):
            return None
        if config.device == "auto":
            return None
    if config.device == "cpu":
        return None
    if config.device.startswith("cuda:"):
        index = config.device.split(":", 1)[1]
        if index.isdigit():
            return int(index)
        raise ValueError(f"invalid CUDA device ordinal: {config.device!r}")
    if config.device in ("cuda", "auto"):
        try:
            torch: Any = importlib.import_module("torch")
            if torch.cuda.is_available():
                return int(torch.cuda.current_device())
        except ModuleNotFoundError as error:
            if error.name != "torch":
                raise
        if config.device == "cuda":
            return 0
    return None


def _resolve_cuda_gpu(
    facts: RuntimeFacts, cuda_index: int
) -> tuple[Optional[GPUState], Optional[str]]:
    """Map native CUDA ordinal CUDA_INDEX to its management GPUState via RuntimeFacts.cuda_uuids."""
    if facts.gpus is None:
        return None, "GPU runtime facts are unavailable"
    cuda_gpus = [gpu for gpu in facts.gpus if gpu.backend == "CUDA"]
    by_uuid = {gpu.uuid: gpu for gpu in cuda_gpus}
    if facts.cuda_uuids is not None:
        if not (0 <= cuda_index < len(facts.cuda_uuids)):
            return (
                None,
                f"native cuda:{cuda_index} out of range for {len(facts.cuda_uuids)} CUDA devices",
            )
        target_uuid = facts.cuda_uuids[cuda_index]
        target = by_uuid.get(target_uuid)
        if target is None:
            return None, f"no management reading for native cuda:{cuda_index} ({target_uuid})"
    elif len(cuda_gpus) == 1 and cuda_index == 0:
        target = cuda_gpus[0]
    else:
        return (
            None,
            f"cannot map native cuda:{cuda_index} without RuntimeFacts.cuda_uuids ordering",
        )
    return target, None


def _match_characteristics_gpu(
    characteristics: Optional[Characteristics], gpu_uuid: Optional[str]
) -> Optional[GPU]:
    """Find the machine characteristics GPU row positively matching GPU_UUID."""
    if characteristics is None or gpu_uuid is None:
        return None
    for gpu_row in characteristics["gpus"]:
        if gpu_row["uuid"] == gpu_uuid:
            return gpu_row
    return None


def _resolve_unified_memory(
    config: CourierConfig,
    backend: Optional[CourierBackend],
    cuda_index: Optional[int],
    target_gpu: Optional[GPUState],
    characteristics: Optional[Characteristics],
) -> bool:
    """Determine whether the positively identified CUDA device shares host memory (ADR 0003)."""
    if cuda_index is None:
        return False
    if config.unified_memory is not None:
        return config.unified_memory
    if target_gpu is not None and characteristics is not None:
        matched = _match_characteristics_gpu(characteristics, target_gpu.uuid)
        if matched is not None:
            return bool(characteristics["memory"]["unified"] or matched["integrated"])
        if not characteristics["gpus"] and characteristics["memory"]["unified"]:
            return True
    if backend is not None:
        unified_fn = getattr(backend, "is_unified_memory", None)
        if callable(unified_fn):
            return bool(unified_fn())
    try:
        torch: Any = importlib.import_module("torch")
        if torch.cuda.is_available() and 0 <= cuda_index < int(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(cuda_index)
            return bool(getattr(props, "is_integrated", False))
    except (ModuleNotFoundError, RuntimeError, AssertionError):
        pass
    return False


def check_staging_budget(
    config: CourierConfig,
    *,
    backend: Optional[CourierBackend] = None,
    runtime_facts: Optional[RuntimeFacts] = None,
    characteristics: Optional[Characteristics] = None,
) -> StagingBudget:
    """Account for all concurrently live Courier staging allocations (ADR 0003).

    Charges the full active + lookahead set (``config.num_slots``) in the actual memory
    pool holding each buffer:
    - CPU backend: host staging ring PLUS destination bytearrays in host RAM.
    - Discrete CUDA backend (preallocated or on-demand): host pinned staging ring in host RAM
      and all ``num_slots`` concurrently live layer tensors in the resolved CUDA device's VRAM.
    - Unified/integrated CUDA backend (e.g. GB10): combined host staging ring PLUS CUDA
      destinations charged against host RAM room, following ``strategy/estimate.py``'s unified
      capacity contract when ``free_bytes`` is unavailable on a positively identified shared GPU.

    Uses ``inferssd.strategy.inputs.read_runtime(native_cuda=...)`` and ``cuda_uuids``
    mapping. When ``config.enforce_memory_budget`` is true, unavailable host or device
    bounds, missing or ambiguous device mappings, and unknown discrete VRAM fail closed.
    """
    align = config.direct_io.effective_alignment_bytes
    per_host_slot = align_up(config.slot_bytes + align - 1, align)
    cuda_index = _resolve_cuda_index(config, backend)
    if cuda_index is not None:
        host_staging = config.num_slots * per_host_slot
        device_staging = config.num_slots * config.slot_bytes
    else:
        # CPUBackend.allocate_device allocates a destination bytearray in host RAM for
        # each concurrently live active/lookahead transfer alongside the staging ring.
        host_staging = config.num_slots * (per_host_slot + config.slot_bytes)
        device_staging = 0

    facts = runtime_facts
    facts_error: Optional[str] = None
    if facts is None and config.enforce_memory_budget:
        try:
            facts = read_runtime(
                memory_budget_bytes=config.memory_budget_bytes,
                native_cuda=cuda_index is not None,
            )
        except (OSError, RuntimeError, ValueError) as error:
            facts_error = str(error)
            facts = None

    target_gpu: Optional[GPUState] = None
    device_error: Optional[str] = None
    if cuda_index is not None:
        if facts is None:
            device_error = facts_error or "runtime facts are unavailable"
        else:
            target_gpu, device_error = _resolve_cuda_gpu(facts, cuda_index)

    unified = _resolve_unified_memory(config, backend, cuda_index, target_gpu, characteristics)
    effective_host_staging = host_staging + device_staging if unified else host_staging

    host_candidates = [
        value
        for value in (
            facts.available_bytes if facts is not None else None,
            facts.memory_budget_bytes if facts is not None else None,
            config.memory_budget_bytes,
        )
        if value is not None
    ]
    host_budget: Optional[int] = (
        max(0, min(host_candidates) - config.host_reserve_bytes) if host_candidates else None
    )

    device_budget: Optional[int] = None
    if cuda_index is not None and target_gpu is not None:
        matched_gpu = _match_characteristics_gpu(characteristics, target_gpu.uuid)
        vram_total = int(matched_gpu["vram_total_bytes"]) if matched_gpu is not None else 0
        free_vram = target_gpu.free_bytes
        if unified:
            # Follow strategy/estimate.py:_unified_gpu for a positively identified shared GPU:
            # bound device capacity by host room, reported device limits, and reserves.
            if host_budget is None:
                device_error = facts_error or "host memory room is unavailable for unified CUDA"
            else:
                device_cap = host_budget
                if free_vram is not None and vram_total > 0:
                    device_cap = min(
                        device_cap,
                        max(0, min(free_vram, vram_total) - config.device_reserve_bytes),
                    )
                elif free_vram is not None:
                    device_cap = min(device_cap, max(0, free_vram - config.device_reserve_bytes))
                elif vram_total > 0:
                    device_cap = min(device_cap, max(0, vram_total - config.device_reserve_bytes))
                else:
                    device_cap = max(0, device_cap - config.device_reserve_bytes)
                device_budget = device_cap
        else:
            if free_vram is None:
                device_error = f"free VRAM is unavailable for cuda:{cuda_index} ({target_gpu.uuid})"
            else:
                avail = min(free_vram, vram_total) if vram_total > 0 else free_vram
                device_budget = max(0, avail - config.device_reserve_bytes)

    budget = StagingBudget(
        host_staging_bytes=effective_host_staging,
        device_staging_bytes=device_staging,
        host_budget_bytes=host_budget,
        device_budget_bytes=device_budget,
        unified_memory=unified,
    )
    if config.enforce_memory_budget:
        if host_budget is None:
            detail = f": {facts_error}" if facts_error else ""
            raise RuntimeError(f"cannot establish diffusion host memory budget{detail}")
        if effective_host_staging > host_budget:
            pool_note = " (unified host+CUDA pool)" if unified else ""
            raise MemoryError(
                f"diffusion host staging needs {effective_host_staging} bytes{pool_note} "
                f"({config.num_slots} concurrently live slots), "
                f"exceeding usable host budget {host_budget} bytes"
            )
        if cuda_index is not None:
            if device_budget is None:
                raise RuntimeError(
                    f"cannot establish diffusion device memory budget for cuda:{cuda_index}: "
                    f"{device_error or 'unknown error'}"
                )
            if device_staging > device_budget:
                raise MemoryError(
                    f"diffusion device staging needs {device_staging} bytes "
                    f"({config.num_slots} concurrently live slots) on cuda:{cuda_index}, "
                    f"exceeding usable device budget {device_budget} bytes"
                )
    return budget


class Courier:
    """Stage an active layer and its lookahead. Call from one host thread."""

    def __init__(
        self,
        config: CourierConfig,
        *,
        backend: Optional[CourierBackend] = None,
        runtime_facts: Optional[RuntimeFacts] = None,
        characteristics: Optional[Characteristics] = None,
    ) -> None:
        self.config = config
        self._alignment = config.direct_io.effective_alignment_bytes
        self._backend = backend if backend is not None else _select_backend(config.device)
        self._staging_budget = check_staging_budget(
            config,
            backend=self._backend,
            runtime_facts=runtime_facts,
            characteristics=characteristics,
        )
        self._slots: list[_Slot] = []
        self._next = 0
        self._closed = False
        self._failed = False
        with ExitStack() as cleanup:
            self._reader = cleanup.enter_context(DirectReader(config.direct_io))
            self._worker = (
                cleanup.enter_context(ThreadPoolExecutor(1, thread_name_prefix="ssd-courier"))
                if config.background_thread
                else None
            )
            self._disk = (
                cleanup.enter_context(ThreadPoolExecutor(1, thread_name_prefix="ssd-stage"))
                if config.mode == "tensor_pipeline"
                else None
            )
            with self._backend.copy_scope():
                for _ in range(config.num_slots):
                    host = self._backend.allocate_host(config.slot_bytes + self._alignment - 1)
                    cleanup.callback(host.raw.release)
                    slot = _Slot(host, buffer_skew(host.raw, self._alignment))
                    self._slots.append(slot)
                    if config.preallocate_gpu_slots:
                        slot.gpu = self._backend.allocate_device(config.slot_bytes)
            if self._worker is not None:
                # Pay the executor's thread startup cost before the first prefetch.
                self._worker.submit(lambda: None).result()
            cleanup.pop_all()

    @property
    def active_io_backend(self) -> str:
        return self._reader.active_backend

    @property
    def staging_budget(self) -> StagingBudget:
        return self._staging_budget

    def _validate_specs(
        self, weights: Mapping[str, TensorSpec]
    ) -> list[tuple[str, TensorSpec, Any]]:
        validated: list[tuple[str, TensorSpec, Any]] = []
        for name, spec in weights.items():
            dtype_name = spec.dtype[6:] if spec.dtype.startswith("torch.") else spec.dtype
            if dtype_name not in _DTYPES:
                raise ValueError(f"unsupported dtype {spec.dtype!r} for {name!r}")
            canonical, itemsize = _DTYPES[dtype_name]
            if (
                any(type(dim) is not int or dim < 0 for dim in spec.shape)
                or math.prod(spec.shape) * itemsize != spec.source.nbytes
            ):
                raise ValueError(f"shape or dtype does not match the file range for {name!r}")
            dtype = self._backend.dtype(canonical)
            validated.append((name, spec, dtype))
        return validated

    def _plan_uncoalesced(self, validated: Sequence[tuple[str, TensorSpec, Any]]) -> list[_Window]:
        windows: list[_Window] = []
        cursor = 0
        for name, spec, dtype in validated:
            windows.append(_Window(name, spec, dtype, cursor, cursor))
            cursor += spec.source.span_for(self._alignment)
        if cursor > self.config.slot_bytes:
            raise ValueError(
                f"layer needs {cursor} bytes, slot capacity is {self.config.slot_bytes}"
            )
        return windows

    def _plan_coalesced(
        self,
        weights: Mapping[str, TensorSpec],
        validated: Sequence[tuple[str, TensorSpec, Any]],
    ) -> tuple[list[ReadSpan], list[_Window], int]:
        spans = plan_direct_spans(
            weights,
            max_span_bytes=self.config.effective_coalesce_max_bytes,
            alignment=self._alignment,
        )
        host_offsets: dict[str, int] = {}
        for span in spans:
            for item in span.slices:
                host_offsets[item.key] = item.slot_offset

        host_needed = max((span.slot_offset + span.span_bytes for span in spans), default=0)
        windows: list[_Window] = []
        dev_cursor = 0
        for name, spec, dtype in validated:
            host_off = host_offsets.get(name, 0)
            windows.append(_Window(name, spec, dtype, host_off, dev_cursor))
            dev_cursor += align_up(spec.source.nbytes, _GPU_ALIGN)

        needed = max(host_needed, dev_cursor)
        if needed > self.config.slot_bytes:
            raise ValueError(
                f"layer needs {needed} bytes, slot capacity is {self.config.slot_bytes}"
            )
        return spans, windows, host_needed

    def _fill_window(self, slot: _Slot, row: _Window) -> tuple[ReadStats, float]:
        start = perf_counter()
        source = row.spec.source
        cursor = slot.base + row.host_offset
        with slot.host.raw[cursor : cursor + source.span_for(self._alignment)] as target:
            stats = self._reader.read_aligned_into(source, target)
        return stats, perf_counter() - start

    def _fill_spans(
        self, slot: _Slot, spans: Sequence[ReadSpan], total_bytes: int
    ) -> tuple[ReadStats, float]:
        start = perf_counter()
        if not spans or total_bytes == 0:
            return ReadStats(), 0.0
        with slot.host.raw[slot.base : slot.base + total_bytes] as target:
            stats = self._reader.read_spans_into(spans, target)
        return stats, perf_counter() - start

    def _fill_single_span(self, slot: _Slot, span: ReadSpan) -> tuple[ReadStats, float]:
        start = perf_counter()
        local_span = ReadSpan(
            path=span.path,
            file_offset=span.file_offset,
            span_bytes=span.span_bytes,
            slot_offset=0,
            payload_start=span.payload_start,
            payload_end=span.payload_end,
            slices=span.slices,
            identity=span.identity,
        )
        cursor = slot.base + span.slot_offset
        with slot.host.raw[cursor : cursor + span.span_bytes] as target:
            stats = self._reader.read_spans_into((local_span,), target)
        return stats, perf_counter() - start

    def prefetch(
        self, layer_id: Union[str, int], weights: Mapping[str, TensorSpec]
    ) -> LayerTransfer:
        """Reserve a slot and submit staging, returning a handle for the layer."""
        if self._closed or self._failed:
            raise RuntimeError("courier is closed or unusable after a stream failure")
        if self._find(layer_id) is not None:
            raise ValueError(f"layer {layer_id!r} already has a reserved courier slot")
        slot: Optional[_Slot] = None
        index = 0
        for step in range(len(self._slots)):
            candidate_index = (self._next + step) % len(self._slots)
            candidate = self._slots[candidate_index]
            if candidate.transfer is None:
                index = candidate_index
                slot = candidate
                break
        if slot is None:
            raise RuntimeError("all courier slots are reserved; release a layer before prefetching")

        snapshot = dict(weights)
        if self._worker is None:
            pending: Future[_StagedLayer] = Future()
            pending.set_result(self._stage(layer_id, index, slot, snapshot))
        else:
            pending = self._worker.submit(self._stage, layer_id, index, slot, snapshot)
        transfer = LayerTransfer(self, slot, layer_id, pending)
        slot.transfer = transfer
        self._next = (index + 1) % len(self._slots)
        return transfer

    def _find(self, layer_id: Union[str, int]) -> Optional[LayerTransfer]:
        for slot in self._slots:
            transfer = slot.transfer
            if transfer is not None and transfer.layer_id == layer_id:
                return transfer
        return None

    def _get_transfer(self, layer_id: Union[str, int]) -> LayerTransfer:
        if self._closed:
            raise RuntimeError("courier is closed")
        transfer = self._find(layer_id)
        if transfer is None:
            raise KeyError(f"no prefetched layer {layer_id!r}")
        return transfer

    def collect(self, layer_id: Union[str, int], compute_stream: Any = None) -> Mapping[str, Any]:
        """Collect staged tensors and queue their readiness wait on the compute stream."""
        return self._get_transfer(layer_id).wait(compute_stream)

    def release(self, layer_id: Union[str, int]) -> None:
        """Release a layer after queuing all compute that uses its weights."""
        self._get_transfer(layer_id).release()

    def _stage(
        self,
        layer: Union[str, int],
        index: int,
        slot: _Slot,
        weights: Mapping[str, TensorSpec],
    ) -> _StagedLayer:
        if self._failed:
            raise RuntimeError("courier is unusable after a stream failure")
        validated = self._validate_specs(weights)
        spans: Optional[list[ReadSpan]] = None
        host_needed = 0
        if self.config.coalesce_reads:
            spans, windows, host_needed = self._plan_coalesced(weights, validated)
        else:
            windows = self._plan_uncoalesced(validated)
        sync_time = 0.0
        try:
            if slot.copy_done is not None:
                # Only this host-side fence protects the pinned bytes from reuse.
                # The separate compute fence is enqueued on the copy stream.
                sync_start = perf_counter()
                slot.copy_done.synchronize()
                sync_time = perf_counter() - sync_start
            if slot.gpu is None and slot.compute_done is not None:
                # On-demand destinations handed off with record_stream remain unavailable to
                # the allocator until the consumer stream finishes; synchronize before
                # allocating replacement storage so live destinations stay bounded to num_slots.
                sync_start = perf_counter()
                slot.compute_done.synchronize()
                slot.compute_done = None
                sync_time += perf_counter() - sync_start
            with self._backend.copy_scope():
                if spans is not None:
                    staged = self._ship_coalesced(
                        layer, index, slot, spans, windows, host_needed, sync_time
                    )
                else:
                    staged = self._ship_uncoalesced(layer, index, slot, windows, sync_time)
        except BaseException as error:
            # A partial issue may already be reading this slot's pinned bytes.
            try:
                self._backend.synchronize_copy()
            except BaseException as sync_error:
                self._failed = True
                add_note = getattr(error, "add_note", None)
                if callable(add_note):
                    add_note(f"copy stream cleanup failed: {sync_error!r}")
            raise
        slot.copy_done = staged.ready
        return staged

    def _copy_row(
        self,
        slot: _Slot,
        row: _Window,
        host_byte_offset: int,
        tensors: dict[str, Any],
        timings: list[tuple[Event, Event]],
    ) -> tuple[float, float]:
        backend = self._backend
        size = row.spec.source.nbytes
        alloc_time = 0.0
        device_offset = row.device_offset
        device_buffer = slot.gpu
        if device_buffer is None:
            start = perf_counter()
            device_buffer = backend.allocate_device(size)
            alloc_time = perf_counter() - start
            device_offset = 0

        start = perf_counter()
        if size:
            first = backend.record(timing=True) if backend.timed_copies else None
            backend.copy(
                device_buffer[device_offset : device_offset + size],
                slot.host,
                host_byte_offset,
                size,
            )
            if first is not None:
                timings.append((first, backend.record(timing=True)))
        tensors[row.name] = backend.tensor_view(device_buffer, device_offset, row.spec, row.dtype)
        return alloc_time, perf_counter() - start

    def _ship_uncoalesced(
        self,
        layer: Union[str, int],
        index: int,
        slot: _Slot,
        windows: list[_Window],
        sync_time: float,
    ) -> _StagedLayer:
        backend = self._backend
        counts = ReadStats()
        read_time = alloc_time = issue_time = 0.0
        timings: list[tuple[Event, Event]] = []
        tensors: dict[str, Any] = {}
        pending: Optional[Future[tuple[ReadStats, float]]] = None
        if self._disk is None:
            for window in windows:
                stats, seconds = self._fill_window(slot, window)
                counts += stats
                read_time += seconds
        elif windows:
            pending = self._disk.submit(self._fill_window, slot, windows[0])

        try:
            if slot.compute_done is not None:
                backend.wait_to_copy(slot.compute_done)
            for position, row in enumerate(windows):
                if pending is not None:
                    stats, seconds = pending.result()
                    counts += stats
                    read_time += seconds
                    pending = None
                    if position + 1 < len(windows):
                        assert self._disk is not None
                        pending = self._disk.submit(self._fill_window, slot, windows[position + 1])

                host_offset = (
                    slot.base + row.host_offset + row.spec.source.skew_for(self._alignment)
                )
                row_alloc, row_issue = self._copy_row(slot, row, host_offset, tensors, timings)
                alloc_time += row_alloc
                issue_time += row_issue
            ready = backend.record()
        finally:
            if pending is not None and not pending.cancel():
                # Wait even when copy issuance failed, before allowing slot reuse.
                wait((pending,))

        slot.compute_done = None
        summary = TelemetrySummary(
            logical_bytes=counts.logical_bytes,
            direct_bytes=counts.direct_bytes,
            fallback_bytes=counts.fallback_bytes,
            syscall_bytes=counts.syscall_bytes,
            layer=layer,
            slot=index,
            direct_read_s=read_time,
            h2d_issue_s=issue_time,
            alloc_wait_s=alloc_time,
            slot_sync_s=sync_time,
        )
        return _StagedLayer(tensors, summary, ready, timings)

    def _ship_coalesced(
        self,
        layer: Union[str, int],
        index: int,
        slot: _Slot,
        spans: list[ReadSpan],
        windows: list[_Window],
        host_needed: int,
        sync_time: float,
    ) -> _StagedLayer:
        backend = self._backend
        counts = ReadStats()
        read_time = alloc_time = issue_time = 0.0
        timings: list[tuple[Event, Event]] = []
        tensors: dict[str, Any] = {}
        pending: Optional[Future[tuple[ReadStats, float]]] = None

        if self._disk is None:
            stats, seconds = self._fill_spans(slot, spans, host_needed)
            counts += stats
            read_time += seconds
            if slot.compute_done is not None:
                backend.wait_to_copy(slot.compute_done)
            for row in windows:
                row_alloc, row_issue = self._copy_row(
                    slot, row, slot.base + row.host_offset, tensors, timings
                )
                alloc_time += row_alloc
                issue_time += row_issue
            ready = backend.record()
        else:
            # Map each tensor to the final span covering its contiguous slot bytes.
            empty_rows: list[_Window] = []
            ready_at: dict[int, list[_Window]] = {pos: [] for pos in range(len(spans))}
            for row in windows:
                size = row.spec.source.nbytes
                if size == 0:
                    empty_rows.append(row)
                    continue
                row_end = row.host_offset + size
                last_span = 0
                for pos, span in enumerate(spans):
                    span_end = span.slot_offset + span.span_bytes
                    if span.slot_offset < row_end and span_end > row.host_offset:
                        last_span = pos
                ready_at[last_span].append(row)

            if spans:
                pending = self._disk.submit(self._fill_single_span, slot, spans[0])
            try:
                if slot.compute_done is not None:
                    backend.wait_to_copy(slot.compute_done)
                for row in empty_rows:
                    row_alloc, row_issue = self._copy_row(
                        slot, row, slot.base + row.host_offset, tensors, timings
                    )
                    alloc_time += row_alloc
                    issue_time += row_issue
                for pos in range(len(spans)):
                    if pending is not None:
                        stats, seconds = pending.result()
                        counts += stats
                        read_time += seconds
                        pending = None
                        if pos + 1 < len(spans):
                            assert self._disk is not None
                            pending = self._disk.submit(
                                self._fill_single_span, slot, spans[pos + 1]
                            )
                    for row in ready_at[pos]:
                        row_alloc, row_issue = self._copy_row(
                            slot, row, slot.base + row.host_offset, tensors, timings
                        )
                        alloc_time += row_alloc
                        issue_time += row_issue
                ready = backend.record()
            finally:
                if pending is not None and not pending.cancel():
                    wait((pending,))

        slot.compute_done = None
        summary = TelemetrySummary(
            logical_bytes=counts.logical_bytes,
            direct_bytes=counts.direct_bytes,
            fallback_bytes=counts.fallback_bytes,
            syscall_bytes=counts.syscall_bytes,
            layer=layer,
            slot=index,
            direct_read_s=read_time,
            h2d_issue_s=issue_time,
            alloc_wait_s=alloc_time,
            slot_sync_s=sync_time,
        )
        return _StagedLayer(tensors, summary, ready, timings)

    def close(self) -> None:
        """Drain owned I/O and GPU work, then release staging buffers and descriptors."""
        if self._closed:
            return
        self._closed = True
        try:
            with ExitStack() as cleanup:
                cleanup.callback(self._reader.close)
                if self._disk is not None:
                    cleanup.callback(self._disk.shutdown)
                for slot in self._slots:
                    cleanup.callback(self._close_slot, slot)
                cleanup.callback(self._backend.synchronize_copy)
                if self._worker is not None:
                    cleanup.callback(self._worker.shutdown)
        finally:
            self._slots.clear()

    @staticmethod
    def _close_slot(slot: _Slot) -> None:
        try:
            if slot.transfer is not None:
                slot.transfer._discard_on_close()
            if slot.compute_done is not None:
                slot.compute_done.synchronize()
        finally:
            slot.host.raw.release()
            slot.host.owner = None
            slot.gpu = None
            slot.copy_done = None
            slot.compute_done = None

    def __enter__(self) -> Courier:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
