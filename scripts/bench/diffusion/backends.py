"""Weight-source adapters for the DiT block stack benchmark harness.

Adapted from ssdiffuse (https://github.com/samuelyeung03/ssdiffuse),
Copyright 2026 Samuel Man Hin Yeung, licensed under Apache-2.0.
Modified for InferSSD integration (inferssd.diffusion CourierLoader with
coalesced direct spans and native libinferssd_io read_ring support, plus
Python 3.9+ compatibility).
"""

from __future__ import annotations

import ctypes
import mmap
import os
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import AbstractContextManager, ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, TypeVar

import torch

from inferssd.diffusion import ALIGNMENT
from scripts.bench.diffusion.workload import Checkpoint, TensorSlice

READ_CHUNK_BYTES = 32 * 2**20

_T1 = TypeVar("_T1")
_T2 = TypeVar("_T2")


def _zip_strict(left: Sequence[_T1], right: Sequence[_T2]) -> Iterator[Tuple[_T1, _T2]]:
    if len(left) != len(right):
        raise ValueError(f"sequence length mismatch: {len(left)} != {len(right)}")
    return iter(zip(left, right))


def attention_kernel(backend: str) -> AbstractContextManager[Any]:
    from torch.nn.attention import SDPBackend, sdpa_kernel

    fused = {
        "cudnn": SDPBackend.CUDNN_ATTENTION,
        "flash": SDPBackend.FLASH_ATTENTION,
        "efficient": SDPBackend.EFFICIENT_ATTENTION,
    }
    return sdpa_kernel(list(fused.values()) if backend == "auto" else fused[backend])


@contextmanager
def safe_opener(checkpoint: Checkpoint) -> Iterator[Callable[[TensorSlice], torch.Tensor]]:
    from safetensors import safe_open

    with ExitStack() as resources:
        files = {
            shard: resources.enter_context(safe_open(str(shard), framework="pt", device="cpu"))
            for shard in checkpoint.shards
        }
        yield lambda entry: files[entry.shard].get_tensor(entry.key)


def assign(block: torch.nn.Module, tensors: Dict[str, torch.Tensor]) -> None:
    block.load_state_dict(tensors, strict=True, assign=True)


def map_model(model: torch.nn.Module, checkpoint: Checkpoint) -> None:
    # safetensors shares the original mmap storage. Only the offload library
    # decides which copies are materialized or pinned.
    with safe_opener(checkpoint) as tensor:
        for module, entries in _zip_strict(model.blocks, checkpoint.blocks):
            assign(module, {entry.name: tensor(entry) for entry in entries})


def on_demand(
    model: torch.nn.Module,
    checkpoint: Checkpoint,
    tensor: Callable[[TensorSlice], torch.Tensor],
    args: Tuple[Any, ...],
) -> torch.Tensor:
    x, *support = args
    for block, entries in _zip_strict(model.blocks, checkpoint.blocks):
        assign(block, {entry.name: tensor(entry).to("cuda:0") for entry in entries})
        x = block(x, *support)
        block.to("meta")
    return x


def align_up(nbytes: int) -> int:
    return (nbytes + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT


@dataclass(frozen=True)
class ReadSpan:
    shard: Path
    source: int
    destination: int
    amount: int
    required: int


@dataclass(frozen=True)
class ReadPlan:
    spans: Tuple[ReadSpan, ...]
    tensor_offsets: Dict[str, int]
    slot_bytes: int


def direct_plan(entries: List[TensorSlice]) -> ReadPlan:
    """Plan aligned direct spans via the shared inferssd.diffusion.plan_direct_spans.

    Splits contiguous same-file runs at READ_CHUNK_BYTES (32 MiB), the fixed chunk
    protocol of the standalone ssd_direct_staged preadv reference baseline.
    """
    from inferssd.diffusion import FileRange, TensorSpec, plan_direct_spans

    specs = {
        entry.name: (
            entry.spec
            if entry.spec is not None
            else TensorSpec(
                source=FileRange(str(entry.shard), entry.offset, entry.nbytes),
                shape=entry.shape,
                dtype="BF16",
            )
        )
        for entry in entries
    }
    shared = plan_direct_spans(specs, max_span_bytes=READ_CHUNK_BYTES, alignment=ALIGNMENT)
    spans = tuple(
        ReadSpan(
            shard=Path(span.path),
            source=span.file_offset,
            destination=span.slot_offset,
            amount=span.span_bytes,
            required=span.required_bytes,
        )
        for span in shared
    )
    offsets: Dict[str, int] = {}
    for span in shared:
        for item in span.slices:
            offsets[item.key] = item.slot_offset
    slot_bytes = max((span.slot_offset + span.span_bytes for span in shared), default=0)
    return ReadPlan(spans, offsets, slot_bytes)


def pread_aligned(fd: int, view: memoryview, span: ReadSpan) -> int:
    if not hasattr(os, "preadv"):
        raise RuntimeError("pread_aligned requires POSIX os.preadv")
    received = 0
    target = view[span.destination : span.destination + span.amount]
    while received < span.required:
        count = os.preadv(fd, [target[received:]], span.source + received)
        received += count
        if count == 0 or received % ALIGNMENT:
            break
    if received < span.required:
        raise OSError(
            f"short O_DIRECT read in {span.shard} at {span.source}: {received}/{span.required}"
        )
    return received


class CourierLoader:
    """Stream DiT block weights through inferssd.diffusion.Courier with coalesced direct I/O."""

    def __init__(
        self,
        checkpoint: Checkpoint,
        workers: int,
        resources: ExitStack,
        *,
        prefetch_depth: int = 1,
        io_backend: str = "native",
        native_lib_path: Optional[str] = None,
        device: str = "cuda:0",
        coalesce_reads: bool = True,
        coalesce_max_bytes: Optional[int] = None,
        strict_direct: bool = True,
        storage: Optional[Any] = None,
        memory_budget_bytes: Optional[int] = None,
    ) -> None:
        if type(prefetch_depth) is not int or prefetch_depth < 1:
            raise ValueError("prefetch_depth must be a positive integer")
        if io_backend not in ("native", "python"):
            raise ValueError(f"unsupported io_backend: {io_backend!r}")

        from inferssd.diffusion import (
            Courier,
            CourierConfig,
            FileRange,
            TensorSpec,
            derive_direct_io_config,
            required_slot_bytes,
        )

        self.checkpoint = checkpoint
        self.prefetch_depth = prefetch_depth
        self.num_slots = max(2, prefetch_depth + 1)
        self.io_backend = io_backend
        self.native_lib_path = native_lib_path
        self.device = device
        self.coalesce_reads = coalesce_reads
        self.block_specs: List[Dict[str, Any]] = [
            {
                entry.name: (
                    entry.spec
                    if entry.spec is not None
                    else TensorSpec(
                        source=FileRange(str(entry.shard), entry.offset, entry.nbytes),
                        shape=entry.shape,
                        dtype="BF16",
                    )
                )
                for entry in entries
            }
            for entries in checkpoint.blocks
        ]
        alignment = storage["alignment_bytes"] if storage is not None else ALIGNMENT
        slot_bytes = max(
            required_slot_bytes(
                specs,
                coalesce=coalesce_reads,
                max_span_bytes=coalesce_max_bytes,
                alignment=alignment,
            )
            for specs in self.block_specs
        )
        direct_cfg = derive_direct_io_config(
            storage,
            workload_span_bytes=slot_bytes,
            strict_direct=strict_direct,
            io_backend=io_backend,  # type: ignore[arg-type]
            native_lib_path=native_lib_path,
            num_workers=workers,
        )
        courier_cfg = CourierConfig(
            slot_bytes=slot_bytes,
            direct_io=direct_cfg,
            mode="block",
            num_slots=self.num_slots,
            preallocate_gpu_slots=device.startswith("cuda"),
            device=device,
            background_thread=True,
            prefetch_depth=prefetch_depth,
            coalesce_reads=coalesce_reads,
            coalesce_max_bytes=coalesce_max_bytes,
            memory_budget_bytes=memory_budget_bytes,
        )
        self.courier = Courier(courier_cfg)
        resources.callback(self.courier.close)
        self._step = 0
        self.payload_bytes = 0
        self.direct_read_bytes = 0
        self.fallback_bytes = 0
        self.syscall_bytes = 0
        self.direct_read_s = 0.0

    def active_io_backend(self) -> str:
        active = getattr(self.courier, "active_io_backend", None)
        if isinstance(active, str) and active:
            return active
        return self.io_backend

    def forward(self, model: torch.nn.Module, args: Tuple[Any, ...]) -> torch.Tensor:
        x, *support = args
        blocks = len(model.blocks)
        if blocks != len(self.block_specs):
            raise ValueError(f"block count mismatch: {blocks} != {len(self.block_specs)}")
        compute = torch.cuda.current_stream() if self.device.startswith("cuda") else None
        step = self._step
        self._step += 1

        def key(idx: int) -> str:
            return f"s{step}_b{idx}"

        pending = {
            idx: self.courier.prefetch(key(idx), self.block_specs[idx])
            for idx in range(min(self.prefetch_depth, blocks))
        }

        for idx, block in enumerate(model.blocks):
            transfer = pending.pop(idx)
            next_idx = idx + self.prefetch_depth
            if next_idx < blocks:
                pending[next_idx] = self.courier.prefetch(key(next_idx), self.block_specs[next_idx])
            try:
                raw_tensors = transfer.wait(compute)
                if self.device.startswith("cuda"):
                    tensors = dict(raw_tensors)
                else:
                    specs = self.block_specs[idx]
                    tensors = {
                        name: (
                            value
                            if isinstance(value, torch.Tensor)
                            else torch.frombuffer(
                                bytearray(value), dtype=torch.bfloat16
                            ).view(specs[name].shape)
                        )
                        for name, value in raw_tensors.items()
                    }
                assign(block, tensors)
                x = block(x, *support)
                summary = transfer.telemetry(wait=False)
                self.payload_bytes += summary.logical_bytes
                self.direct_read_bytes += summary.direct_bytes
                self.fallback_bytes += summary.fallback_bytes
                self.syscall_bytes += summary.syscall_bytes
                self.direct_read_s += summary.direct_read_s
            finally:
                transfer.release()
        return x

    def describe(self) -> Dict[str, Any]:
        return {
            "pinned_host_slots": self.num_slots,
            "gpu_weight_slots": self.num_slots,
            "payload_read_bytes": self.payload_bytes,
            "direct_read_bytes": self.direct_read_bytes,
            "direct_syscall_read_bytes": self.syscall_bytes,
            "fallback_read_bytes": self.fallback_bytes,
            "io_backend_requested": self.io_backend,
            "io_backend_active": self.active_io_backend(),
            "coalesce_reads": self.coalesce_reads,
            "direct_read_s": self.direct_read_s,
        }


@dataclass
class Slot:
    host: torch.Tensor
    raw: memoryview
    device: Dict[str, torch.Tensor]
    copied: Any
    used: Any
    submitted: bool = False


class StagedLoader:
    """Stage an active block and its lookahead with event-based ring reuse."""

    def __init__(
        self,
        checkpoint: Checkpoint,
        backend: str,
        workers: int,
        resources: ExitStack,
        *,
        prefetch_depth: int = 1,
    ) -> None:
        if type(prefetch_depth) is not int or prefetch_depth < 1:
            raise ValueError("prefetch_depth must be a positive integer")
        is_direct = backend in ("ssd_direct_staged", "ssd_direct_ours")
        if prefetch_depth > 1 and not is_direct:
            raise ValueError("prefetch_depth above 1 requires ssd_direct_staged or ssd_direct_ours")
        self.checkpoint = checkpoint
        self.backend = backend
        self._is_direct = is_direct
        self.prefetch_depth = prefetch_depth
        self.stream = torch.cuda.Stream()
        self.payload_bytes = 0
        self.direct_read_bytes = 0

        if is_direct:
            if not hasattr(os, "O_DIRECT"):
                raise RuntimeError(f"{backend} requires Linux O_DIRECT")
            self.plans = [direct_plan(entries) for entries in checkpoint.blocks]
            self.files: Dict[Path, int] = {}
            for shard in checkpoint.shards:
                fd = os.open(shard, os.O_RDONLY | os.O_DIRECT)
                resources.callback(os.close, fd)
                self.files[shard] = fd
        else:
            offsets: Dict[str, int] = {}
            size = 0
            for entry in checkpoint.blocks[0]:
                offsets[entry.name] = size
                size += entry.nbytes
            self.plans = [ReadPlan((), offsets, size)] * len(checkpoint.blocks)
            if backend == "pagecache_mmap":
                self.maps: Dict[Path, mmap.mmap] = {}
                for shard in checkpoint.shards:
                    with shard.open("rb") as handle:
                        self.maps[shard] = resources.enter_context(
                            mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_COPY)
                        )
            else:
                # Each LightX2V-style worker opens only the shard needed for its tensor.
                from safetensors import safe_open

                self.safe_open = safe_open

        size = max(plan.slot_bytes for plan in self.plans)
        self.slots: List[Slot] = []
        for _ in range(prefetch_depth + 1):
            slab = torch.empty(size + ALIGNMENT, dtype=torch.uint8, pin_memory=True)
            pad = -slab.data_ptr() % ALIGNMENT
            host = slab[pad : pad + size]
            raw = memoryview((ctypes.c_ubyte * size).from_address(host.data_ptr())).cast("B")
            device = {
                entry.name: torch.empty(entry.shape, device="cuda:0", dtype=torch.bfloat16)
                for entry in checkpoint.blocks[0]
            }
            self.slots.append(Slot(host, raw, device, torch.cuda.Event(), torch.cuda.Event()))
        # The weight storage was allocated on the current stream.
        self.stream.wait_stream(torch.cuda.current_stream())
        resources.callback(self._drain)
        self.pool = resources.enter_context(ThreadPoolExecutor(max_workers=workers))

    def _drain(self) -> None:
        self.stream.synchronize()
        for slot in self.slots:
            if slot.submitted:
                slot.used.synchronize()

    def _stage_tensor(self, slot: Slot, entry: TensorSlice, offset: int) -> int:
        if self.backend == "pagecache_mmap":
            with memoryview(self.maps[entry.shard]) as source:
                slot.raw[offset : offset + entry.nbytes] = source[
                    entry.offset : entry.offset + entry.nbytes
                ]
        else:
            with self.safe_open(str(entry.shard), framework="pt", device="cpu") as handle:
                host = (
                    slot.host[offset : offset + entry.nbytes]
                    .view(torch.bfloat16)
                    .view(entry.shape)
                )
                host.copy_(handle.get_tensor(entry.key))
        return 0

    def _stage(self, index: int) -> List[Future[int]]:
        slot = self.slots[index % len(self.slots)]
        if slot.submitted:
            slot.copied.synchronize()
        plan = self.plans[index]
        if self._is_direct:
            return [
                self.pool.submit(pread_aligned, self.files[span.shard], slot.raw, span)
                for span in plan.spans
            ]
        return [
            self.pool.submit(self._stage_tensor, slot, entry, plan.tensor_offsets[entry.name])
            for entry in self.checkpoint.blocks[index]
        ]

    def forward(self, model: torch.nn.Module, args: Tuple[Any, ...]) -> torch.Tensor:
        x, *support = args
        compute = torch.cuda.current_stream()
        blocks = len(model.blocks)
        pending = {index: self._stage(index) for index in range(min(len(self.slots), blocks))}
        for index, (block, entries) in enumerate(_zip_strict(model.blocks, self.checkpoint.blocks)):
            plan = self.plans[index]
            slot = self.slots[index % len(self.slots)]
            self.direct_read_bytes += sum(job.result() for job in pending.pop(index))
            self.payload_bytes += sum(entry.nbytes for entry in entries)
            with torch.cuda.stream(self.stream):
                if slot.submitted:
                    self.stream.wait_event(slot.used)
                for entry in entries:
                    offset = plan.tensor_offsets[entry.name]
                    slot.device[entry.name].view(torch.uint8).flatten().copy_(
                        slot.host[offset : offset + entry.nbytes], non_blocking=True
                    )
                slot.copied.record(self.stream)
            compute.wait_event(slot.copied)
            try:
                assign(block, slot.device)
                x = block(x, *support)
            finally:
                slot.used.record(compute)
                slot.submitted = True
            # Enqueue after the preceding block's compute is in flight so CPU
            # reads can run concurrently with its compute and the other slot's H2D.
            next_index = index + self.prefetch_depth
            if index >= 1 and next_index < blocks:
                pending[next_index] = self._stage(next_index)
        return x

    def describe(self) -> Dict[str, Any]:
        return {
            "pinned_host_slots": len(self.slots),
            "gpu_weight_slots": len(self.slots),
            "payload_read_bytes": self.payload_bytes,
            "direct_syscall_read_bytes": self.direct_read_bytes if self._is_direct else None,
        }


class LightCPUBuffer:
    """Expose a matched pinned slot to LightX2V's lazy-loading manager."""

    def __init__(self, loader: StagedLoader, slot: Slot) -> None:
        self.loader, self.slot = loader, slot
        self.tensors: Dict[str, torch.Tensor] = {}

    def load_state_dict_from_disk(self, index: int, adapter_block_idx: Any) -> None:
        entries = self.loader.checkpoint.blocks[index]
        offsets = self.loader.plans[index].tensor_offsets
        tasks = [
            self.loader.pool.submit(
                self.loader._stage_tensor, self.slot, entry, offsets[entry.name]
            )
            for entry in entries
        ]
        for task in tasks:
            task.result()
        self.loader.payload_bytes += sum(entry.nbytes for entry in entries)
        self.tensors = {
            entry.name: self.slot.host[offsets[entry.name] : offsets[entry.name] + entry.nbytes]
            .view(torch.bfloat16)
            .view(entry.shape)
            for entry in entries
        }

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return self.tensors


class LightCudaBuffer:
    def __init__(self, tensors: Dict[str, torch.Tensor]) -> None:
        self.tensors = tensors

    def load_state_dict(
        self, tensors: Dict[str, torch.Tensor], block_idx: int, adapter_block_idx: Any
    ) -> None:
        for name, tensor in tensors.items():
            self.tensors[name].copy_(tensor, non_blocking=True)


def lightx2v_forward(manager: Any, model: torch.nn.Module, args: Tuple[Any, ...]) -> torch.Tensor:
    x, *support = args
    compute = torch.cuda.current_stream()
    manager.compute_stream.wait_stream(compute)
    manager.start_prefetch_block(0)
    manager.swap_cpu_buffers()
    manager.init_first_buffer(model.blocks)
    for index, block in enumerate(model.blocks):
        next_index = index + 1
        has_next = next_index < len(model.blocks)
        if has_next:
            manager.start_prefetch_block(next_index)
        with torch.cuda.stream(manager.compute_stream):
            assign(block, manager.cuda_buffers[0].tensors)
            x = block(x, *support)
        if has_next:
            manager.swap_cpu_buffers()
            manager.prefetch_weights(next_index, model.blocks)
            manager.swap_blocks()
    compute.wait_stream(manager.compute_stream)
    return x
