"""Direct reads with optional native ring acceleration and coalesced spans.

Adapted from github.com/samuelyeung03/ssdiffuse (Copyright 2026 Samuel Man Hin Yeung,
Apache License 2.0) for InferSSD with Python 3.9+ compatibility, Windows-safe POSIX
guards, adjacent-extent span coalescing, and native libinferssd_io ring support.
"""

from __future__ import annotations

import ctypes
import errno
import json
import mmap
import os
import stat
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Optional, Protocol, Union

from .config import ALIGNMENT, DirectIOConfig, ReadStats, effective_alignment
from .native_io import (
    NativeFileIdentity,
    NativeIOBackend,
    NativeReadRequest,
    discover_native_io_library,
)

_DIRECT_UNSUPPORTED = {errno.EINVAL, errno.EOPNOTSUPP, errno.ENOSYS}
_MAX_HEADER_BYTES = 100_000_000


def _preadv(fd: int, buffers: Sequence[memoryview], offset: int) -> int:
    preadv: Optional[Callable[[int, Sequence[memoryview], int], int]] = getattr(os, "preadv", None)
    if preadv is None:
        raise OSError(errno.ENOSYS, "preadv is unavailable")
    return preadv(fd, buffers, offset)


def align_up(value: int, alignment: int = ALIGNMENT) -> int:
    """Round value up to the nearest multiple of alignment."""
    if alignment <= 0:
        raise ValueError("alignment must be positive")
    return (value + alignment - 1) // alignment * alignment


def buffer_skew(buffer: memoryview, alignment: int = ALIGNMENT) -> int:
    """Return the number of bytes to skip to reach an aligned address boundary."""
    if alignment <= 0:
        raise ValueError("alignment must be positive")
    if not buffer.c_contiguous:
        raise ValueError("buffer must be C-contiguous")
    with buffer.cast("B") as byte_view:
        address = ctypes.addressof(ctypes.c_char.from_buffer(byte_view))
    return (-address) % alignment


@dataclass(frozen=True)
class FileRange:
    """A byte range inside a regular file."""

    path: Union[str, os.PathLike[str]]
    offset: int
    nbytes: int
    _identity: Optional[tuple[int, int]] = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.offset < 0 or self.nbytes < 0:
            raise ValueError("file offsets and lengths must be nonnegative")

    def aligned_offset_for(self, alignment: int = ALIGNMENT) -> int:
        align = effective_alignment(alignment)
        return self.offset // align * align

    def skew_for(self, alignment: int = ALIGNMENT) -> int:
        return self.offset - self.aligned_offset_for(alignment)

    def span_for(self, alignment: int = ALIGNMENT) -> int:
        align = effective_alignment(alignment)
        return align_up(self.skew_for(align) + self.nbytes, align) if self.nbytes else 0

    @property
    def aligned_offset(self) -> int:
        return self.aligned_offset_for(ALIGNMENT)

    @property
    def skew(self) -> int:
        return self.skew_for(ALIGNMENT)

    @property
    def span(self) -> int:
        return self.span_for(ALIGNMENT)


RangeLike = Union[FileRange, tuple[Union[str, os.PathLike[str]], int, int]]


class MappedTensor(Protocol):
    @property
    def is_cpu(self) -> bool: ...

    def is_contiguous(self) -> bool: ...

    def data_ptr(self) -> int: ...

    def numel(self) -> int: ...

    def element_size(self) -> int: ...


def resolve_mapped_range(address: int, nbytes: int) -> FileRange:
    """Resolve a span inside a single live, regular file mapping on Linux."""
    if address <= 0 or nbytes <= 0:
        raise ValueError("mapping lookup requires a nonempty address range")
    if not hasattr(os, "makedev") or not os.path.exists("/proc/self/maps"):
        raise OSError(errno.ENOSYS, "/proc/self/maps lookup is only supported on Linux")
    with open("/proc/self/maps", encoding="utf-8", errors="surrogateescape") as maps:
        for line in maps:
            parts = line.rstrip("\n").split(maxsplit=5)
            if len(parts) < 5:
                continue
            bounds, mode, offset, dev, inode = parts[:5]
            paths = parts[5:]
            start_s, end_s = bounds.split("-")
            start, end = int(start_s, 16), int(end_s, 16)
            if start <= address < end:
                if address + nbytes > end or not mode.startswith("r") or not paths:
                    break
                path = paths[0]
                if not path.startswith("/"):
                    break
                major_s, minor_s = dev.split(":")
                identity = (os.makedev(int(major_s, 16), int(minor_s, 16)), int(inode))
                try:
                    info = os.stat(path)
                except FileNotFoundError:
                    break
                file_offset = int(offset, 16) + address - start
                if (info.st_dev, info.st_ino) != identity or not stat.S_ISREG(info.st_mode):
                    break
                if file_offset + nbytes <= info.st_size:
                    return FileRange(path, file_offset, nbytes, identity)
                break
    raise ValueError("address range does not resolve to a live file extent")


def locate_tensor(tensor: MappedTensor) -> FileRange:
    """Locate a contiguous CPU tensor whose bytes are backed by an immutable file."""
    if not tensor.is_cpu or not tensor.is_contiguous():
        raise ValueError("mapping lookup requires a contiguous CPU tensor")
    return resolve_mapped_range(tensor.data_ptr(), tensor.numel() * tensor.element_size())


@dataclass(frozen=True)
class TensorSpec:
    """Metadata and file extent of one safetensors tensor."""

    source: FileRange
    shape: tuple[int, ...]
    dtype: str


@dataclass(frozen=True)
class SpanSlice:
    """Location of one logical tensor/range inside a coalesced slot and read span."""

    key: str
    source: FileRange
    offset_in_span: int
    slot_offset: int


@dataclass(frozen=True)
class ReadSpan:
    """One 4 KiB-aligned direct-I/O read covering one or more adjacent file ranges."""

    path: str
    file_offset: int
    span_bytes: int
    slot_offset: int
    payload_start: int
    payload_end: int
    slices: tuple[SpanSlice, ...] = ()
    identity: Optional[tuple[int, int]] = field(default=None, repr=False, compare=False)

    @property
    def required_bytes(self) -> int:
        return self.payload_end

    @property
    def logical_bytes(self) -> int:
        return self.payload_end - self.payload_start


def plan_direct_spans(
    ranges: Union[Mapping[str, Union[FileRange, TensorSpec]], Sequence[FileRange]],
    *,
    max_span_bytes: Optional[int] = None,
    alignment: int = ALIGNMENT,
) -> list[ReadSpan]:
    """Coalesce physically adjacent same-file ranges into bounded aligned ReadSpans.

    Contiguous same-file ranges share one contiguous region inside the packed host
    slot so tensors remain contiguous in memory even when a run is split across
    multiple ReadSpans of at most max_span_bytes (or one full run when None).
    Empty (0-byte) ranges are omitted.
    """
    align = effective_alignment(alignment)
    if max_span_bytes is not None and (
        type(max_span_bytes) is not int or max_span_bytes <= 0 or max_span_bytes % align
    ):
        raise ValueError(f"max_span_bytes must be a positive multiple of {align}")

    items: list[tuple[str, str, FileRange]] = []
    if isinstance(ranges, Mapping):
        for key, value in ranges.items():
            source = value.source if isinstance(value, TensorSpec) else value
            if source.nbytes:
                items.append((key, os.path.abspath(os.fspath(source.path)), source))
    else:
        for index, source in enumerate(ranges):
            if source.nbytes:
                items.append((str(index), os.path.abspath(os.fspath(source.path)), source))

    items.sort(key=lambda item: (item[1], item[2].offset, item[2].nbytes))

    runs: list[list[tuple[str, str, FileRange]]] = []
    for item in items:
        if runs:
            prev_path, prev_range = runs[-1][-1][1], runs[-1][-1][2]
            if (
                prev_path == item[1]
                and prev_range.offset + prev_range.nbytes == item[2].offset
                and (
                    prev_range._identity is None
                    or item[2]._identity is None
                    or prev_range._identity == item[2]._identity
                )
            ):
                runs[-1].append(item)
                continue
        runs.append([item])

    spans: list[ReadSpan] = []
    cursor = 0
    for run in runs:
        first_path = run[0][1]
        first_range = run[0][2]
        last_range = run[-1][2]
        run_start = (first_range.offset // align) * align
        run_end = last_range.offset + last_range.nbytes
        run_aligned_end = align_up(run_end, align)
        run_identity = next((entry[2]._identity for entry in run if entry[2]._identity), None)
        step = run_aligned_end - run_start if max_span_bytes is None else max_span_bytes

        for file_off in range(run_start, run_aligned_end, step):
            amount = min(step, run_aligned_end - file_off)
            chunk_end = file_off + amount
            payload_start = max(file_off, first_range.offset) - file_off
            payload_end = min(chunk_end, run_end) - file_off
            slot_off = cursor + (file_off - run_start)
            chunk_slices = tuple(
                SpanSlice(
                    key=entry_key,
                    source=entry_range,
                    offset_in_span=entry_range.offset - file_off,
                    slot_offset=cursor + (entry_range.offset - run_start),
                )
                for entry_key, _, entry_range in run
                if file_off <= entry_range.offset < chunk_end
            )
            spans.append(
                ReadSpan(
                    path=first_path,
                    file_offset=file_off,
                    span_bytes=amount,
                    slot_offset=slot_off,
                    payload_start=payload_start,
                    payload_end=payload_end,
                    slices=chunk_slices,
                    identity=run_identity,
                )
            )
        cursor += run_aligned_end - run_start
    return spans


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate safetensors header key {key!r}")
        result[key] = value
    return result


def parse_safetensors(path: Union[str, os.PathLike[str]]) -> dict[str, TensorSpec]:
    """Read header metadata and resolve absolute file extents without loading payloads."""
    resolved = Path(path).absolute()
    with resolved.open("rb") as stream:
        info = os.fstat(stream.fileno())
        prefix = stream.read(8)
        length = int.from_bytes(prefix, "little")
        data_start = 8 + length
        if len(prefix) != 8 or not 0 < length <= _MAX_HEADER_BYTES or data_start > info.st_size:
            raise ValueError("invalid safetensors header length")
        header = json.loads(stream.read(length), object_pairs_hook=_unique_object)

    if not isinstance(header, dict):
        raise ValueError("safetensors header must be an object")
    specs: dict[str, TensorSpec] = {}
    identity = (info.st_dev, info.st_ino)
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(entry, dict):
            raise ValueError(f"invalid safetensors tensor {name!r}")
        offsets = entry.get("data_offsets")
        shape = entry.get("shape")
        dtype = entry.get("dtype")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(type(value) is not int for value in offsets)
            or not 0 <= offsets[0] <= offsets[1] <= info.st_size - data_start
        ):
            raise ValueError(f"invalid data_offsets for {name!r}")
        if (
            not isinstance(shape, list)
            or any(type(dim) is not int or dim < 0 for dim in shape)
            or not isinstance(dtype, str)
            or not dtype
        ):
            raise ValueError(f"invalid tensor metadata for {name!r}")
        start, end = offsets
        source = FileRange(resolved, data_start + start, end - start, identity)
        specs[name] = TensorSpec(source, tuple(shape), dtype)

    position = data_start
    for spec in sorted(specs.values(), key=lambda spec: (spec.source.offset, spec.source.nbytes)):
        if spec.source.offset != position:
            raise ValueError("safetensors payload has gaps or overlapping tensors")
        position += spec.source.nbytes
    if position != info.st_size:
        raise ValueError("safetensors payload has unindexed bytes")
    return specs


@dataclass(frozen=True)
class _ChunkJob:
    path: str
    direct_fd: Optional[int]
    initial_identity: Optional[NativeFileIdentity]
    expected_identity: Optional[tuple[int, int]]
    file_offset: int
    buf_offset: int
    amount: int
    payload_start: int
    payload_end: int


class DirectReader:
    """Reuse file descriptors and either a native read ring or preadv thread pool."""

    def __init__(self, config: DirectIOConfig = DirectIOConfig()) -> None:
        self.config = config
        self._alignment = config.effective_alignment_bytes
        chunk = config.chunk_bytes
        assert chunk is not None
        self._chunk = chunk
        self._native: Optional[NativeIOBackend] = None
        self._pool: Optional[ThreadPoolExecutor] = None
        self._lock = Lock()
        self._files: dict[tuple[str, bool], Optional[int]] = {}
        self._closed = False

        if config.io_backend == "native":
            lib_path = discover_native_io_library(config.native_lib_path)
            if lib_path is None:
                missing = config.native_lib_path or "libinferssd_io"
                raise FileNotFoundError(
                    errno.ENOENT,
                    (
                        "native direct-I/O library not found; "
                        "build libinferssd_io or set native_lib_path"
                    ),
                    missing,
                )
            # Route production reads strictly through InferSSD's OS read ring (ADR 0005);
            # surface ABI and ring initialization failures directly without silent fallback.
            self._native = NativeIOBackend(lib_path, ring_depth=config.effective_ring_depth)
        else:
            # Explicit non-production Python os.preadv reference/test baseline.
            if not hasattr(os, "preadv"):
                raise OSError(errno.ENOSYS, "preadv is unavailable")
            if config.num_workers > 1:
                self._pool = ThreadPoolExecutor(config.num_workers, thread_name_prefix="ssd-preadv")

    @property
    def effective_alignment(self) -> int:
        return self._alignment

    @property
    def active_backend(self) -> str:
        if self._native is not None:
            return f"native:{self._native.backend_name}"
        return "python:preadv"

    @property
    def native_backend_name(self) -> Optional[str]:
        return self._native.backend_name if self._native is not None else None

    @property
    def native_library_path(self) -> Optional[str]:
        return self._native.library_path if self._native is not None else None

    def _fd(self, path: str, direct: bool) -> Optional[int]:
        key = (path, direct)
        if key not in self._files:
            if self._native is not None:
                try:
                    if direct:
                        self._files[key] = self._native.open_direct(path)
                    else:
                        self._files[key] = self._native.open_buffered(path)
                except OSError as error:
                    if (
                        not direct
                        or self.config.strict_direct
                        or error.errno not in _DIRECT_UNSUPPORTED
                    ):
                        raise
                    self._files[key] = None
            else:
                try:
                    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
                    if direct:
                        o_direct = getattr(os, "O_DIRECT", None)
                        if o_direct is None:
                            raise OSError(errno.ENOSYS, "O_DIRECT is unavailable", path)
                        flags |= o_direct
                    self._files[key] = os.open(path, flags)
                except OSError as error:
                    if (
                        not direct
                        or self.config.strict_direct
                        or error.errno not in _DIRECT_UNSUPPORTED
                    ):
                        raise
                    self._files[key] = None
        return self._files[key]

    def _read_part_python(
        self,
        fd: Optional[int],
        buffer: memoryview,
        offset: int,
        payload_start: int,
        payload_end: int,
    ) -> ReadStats:
        received = 0
        if fd is not None:
            while received < len(buffer):
                try:
                    with buffer[received:] as target:
                        count = _preadv(fd, [target], offset + received)
                except OSError as error:
                    if self.config.strict_direct or error.errno not in _DIRECT_UNSUPPORTED:
                        raise
                    break
                received += count
                if received >= payload_end or not count or received % self._alignment:
                    break
        logical = payload_end - payload_start
        direct = max(0, min(payload_end, received) - payload_start)
        return ReadStats(logical, direct, logical - direct, received)

    @staticmethod
    def _check_range_python(
        fd: int,
        path: str,
        required_end: int,
        expected_identity: Optional[tuple[int, int]],
    ) -> os.stat_result:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"direct reads require a regular file: {path}")
        if expected_identity is not None and (info.st_dev, info.st_ino) != expected_identity:
            raise OSError(errno.ESTALE, "file differs from the resolved extent", path)
        if required_end > info.st_size:
            raise OSError(errno.EIO, "extent exceeds end of file", path)
        return info

    def _check_range_native(
        self,
        fd: int,
        path: str,
        required_end: int,
        expected_identity: Optional[tuple[int, int]],
    ) -> NativeFileIdentity:
        assert self._native is not None
        ident = self._native.file_identity(fd)
        if expected_identity is not None and not ident.matches_posix(expected_identity):
            raise OSError(errno.ESTALE, "file differs from the resolved extent", path)
        if required_end > ident.size:
            raise OSError(errno.EIO, "extent exceeds end of file", path)
        return ident

    def _validate_spans(self, spans: Sequence[ReadSpan], buffer: memoryview) -> None:
        align = self._alignment
        if buffer.readonly or not buffer.c_contiguous:
            raise ValueError("destination must be writable, C-contiguous, and aligned")
        has_nonzero_span = False
        for span in spans:
            if (
                type(span.file_offset) is not int
                or type(span.span_bytes) is not int
                or type(span.slot_offset) is not int
                or type(span.payload_start) is not int
                or type(span.payload_end) is not int
            ):
                raise ValueError("ReadSpan offsets and lengths must be integers")
            if span.file_offset < 0 or span.span_bytes < 0 or span.slot_offset < 0:
                raise ValueError("ReadSpan offsets and lengths must be nonnegative")
            if (
                span.payload_start < 0
                or span.payload_end < span.payload_start
                or span.payload_end > span.span_bytes
            ):
                raise ValueError("ReadSpan payload interval must lie within [0, span_bytes]")
            if span.file_offset % align or span.span_bytes % align or span.slot_offset % align:
                raise ValueError(f"ReadSpan offsets and lengths must be {align}-byte aligned")
            if span.slot_offset + span.span_bytes > len(buffer):
                raise ValueError("destination must be writable, aligned, and large enough")
            if span.span_bytes > 0:
                has_nonzero_span = True
        if has_nonzero_span and buffer_skew(buffer, align):
            raise ValueError("destination must be writable, aligned, and large enough")

    def read_aligned_into(
        self,
        source: RangeLike,
        destination: Union[memoryview, bytearray, mmap.mmap],
    ) -> ReadStats:
        """Read into an aligned byte buffer of at least source.span_for(alignment) bytes.

        The payload starts at source.skew_for(alignment). Alignment padding is unspecified.
        """
        if not isinstance(source, FileRange):
            source = FileRange(*source)
        with self._lock:
            if self._closed:
                raise RuntimeError("direct reader is closed")
            if not source.nbytes:
                return ReadStats()
            align = self._alignment
            span_bytes = source.span_for(align)
            skew = source.skew_for(align)
            with memoryview(destination) as raw:
                if not raw.c_contiguous:
                    raise ValueError("destination must be writable, aligned, and large enough")
                with raw.cast("B") as buffer:
                    if buffer.readonly or len(buffer) < span_bytes or buffer_skew(buffer, align):
                        raise ValueError("destination must be writable, aligned, and large enough")
                    span = ReadSpan(
                        path=os.path.abspath(os.fspath(source.path)),
                        file_offset=source.aligned_offset_for(align),
                        span_bytes=span_bytes,
                        slot_offset=0,
                        payload_start=skew,
                        payload_end=skew + source.nbytes,
                        identity=source._identity,
                    )
                    return self._read_spans((span,), buffer)

    def read_spans_into(
        self,
        spans: Sequence[ReadSpan],
        destination: Union[memoryview, bytearray, mmap.mmap],
    ) -> ReadStats:
        """Read one or more coalesced ReadSpans into a single aligned buffer."""
        with self._lock:
            if self._closed:
                raise RuntimeError("direct reader is closed")
            if not spans:
                return ReadStats()
            with memoryview(destination) as raw:
                if not raw.c_contiguous:
                    raise ValueError("destination must be writable, aligned, and large enough")
                with raw.cast("B") as buffer:
                    self._validate_spans(spans, buffer)
                    return self._read_spans(spans, buffer)

    def _read_spans(self, spans: Sequence[ReadSpan], buffer: memoryview) -> ReadStats:
        if self._native is not None:
            return self._read_spans_native(spans, buffer)
        return self._read_spans_python(spans, buffer)

    def _read_spans_native(self, spans: Sequence[ReadSpan], buffer: memoryview) -> ReadStats:
        assert self._native is not None
        native = self._native
        base_addr = ctypes.addressof(ctypes.c_char.from_buffer(buffer))
        chunk = self._chunk
        jobs: list[_ChunkJob] = []

        for span in spans:
            if span.span_bytes == 0 or span.logical_bytes == 0:
                continue
            direct_fd = self._fd(span.path, direct=True)
            initial_fd = direct_fd if direct_fd is not None else self._fd(span.path, direct=False)
            assert initial_fd is not None
            initial_ident = self._check_range_native(
                initial_fd,
                span.path,
                span.file_offset + span.required_bytes,
                span.identity,
            )
            for start in range(0, span.span_bytes, chunk):
                end = min(start + chunk, span.span_bytes)
                first = max(start, span.payload_start)
                last = min(end, span.payload_end)
                if last <= first:
                    continue
                jobs.append(
                    _ChunkJob(
                        path=span.path,
                        direct_fd=direct_fd,
                        initial_identity=initial_ident,
                        expected_identity=span.identity,
                        file_offset=span.file_offset + start,
                        buf_offset=span.slot_offset + start,
                        amount=end - start,
                        payload_start=first - start,
                        payload_end=last - start,
                    )
                )

        received_per_job = [0] * len(jobs)
        active = [idx for idx, job in enumerate(jobs) if job.direct_fd is not None]

        while active:
            reqs = [
                NativeReadRequest(
                    fd=jobs[idx].direct_fd or 0,
                    offset=jobs[idx].file_offset + received_per_job[idx],
                    nbytes=jobs[idx].amount - received_per_job[idx],
                    dst_addr=base_addr + jobs[idx].buf_offset + received_per_job[idx],
                    user_data=idx,
                )
                for idx in active
            ]
            completions = native.read_batch(reqs)
            next_active: list[int] = []
            for idx, comp in zip(active, completions):
                job = jobs[idx]
                if comp.res < 0:
                    err = -comp.res
                    if self.config.strict_direct or err not in _DIRECT_UNSUPPORTED:
                        raise OSError(err, os.strerror(err), job.path)
                    continue
                count = comp.res
                received_per_job[idx] += count
                got = received_per_job[idx]
                if got < job.payload_end and count > 0 and got % self._alignment == 0:
                    next_active.append(idx)
            active = next_active

        total = ReadStats()
        for job, received in zip(jobs, received_per_job):
            logical = job.payload_end - job.payload_start
            direct = max(0, min(job.payload_end, received) - job.payload_start)
            fallback = logical - direct
            total += ReadStats(logical, direct, fallback, received)
            if not fallback:
                continue
            if self.config.strict_direct:
                raise OSError(errno.EIO, "short O_DIRECT read did not cover the extent", job.path)
            fallback_fd = self._fd(job.path, direct=False)
            assert fallback_fd is not None
            fallback_ident = self._check_range_native(
                fallback_fd,
                job.path,
                job.file_offset + job.payload_end,
                job.expected_identity,
            )
            if (
                job.initial_identity is not None
                and fallback_ident.key() != job.initial_identity.key()
            ):
                raise OSError(errno.ESTALE, "file changed before buffered fallback", job.path)
            begin = job.payload_start + direct
            end = begin + fallback
            remaining = end - begin
            cursor = begin
            while remaining > 0:
                got = native.pread_some(
                    fallback_fd,
                    base_addr + job.buf_offset + cursor,
                    remaining,
                    job.file_offset + cursor,
                )
                if not got:
                    raise OSError(
                        errno.EIO, "short buffered read did not cover the extent", job.path
                    )
                cursor += got
                remaining -= got
            total += ReadStats(syscall_bytes=fallback)
        return total

    def _read_spans_python(self, spans: Sequence[ReadSpan], buffer: memoryview) -> ReadStats:
        chunk = self._chunk
        tasks: list[tuple[ReadSpan, Optional[int], os.stat_result, int, int, int, int]] = []
        for span in spans:
            if span.span_bytes == 0 or span.logical_bytes == 0:
                continue
            direct_fd = self._fd(span.path, direct=True)
            initial_fd = direct_fd if direct_fd is not None else self._fd(span.path, direct=False)
            assert initial_fd is not None
            info = self._check_range_python(
                initial_fd,
                span.path,
                span.file_offset + span.required_bytes,
                span.identity,
            )
            for start in range(0, span.span_bytes, chunk):
                end = min(start + chunk, span.span_bytes)
                first = max(start, span.payload_start)
                last = min(end, span.payload_end)
                if last <= first:
                    continue
                tasks.append((span, direct_fd, info, start, end, first - start, last - start))

        def run_task(
            task: tuple[ReadSpan, Optional[int], os.stat_result, int, int, int, int],
        ) -> ReadStats:
            span, direct_fd, _, start, end, payload_start, payload_end = task
            buf_start = span.slot_offset + start
            buf_end = span.slot_offset + end
            with buffer[buf_start:buf_end] as target:
                return self._read_part_python(
                    direct_fd,
                    target,
                    span.file_offset + start,
                    payload_start,
                    payload_end,
                )

        if self._pool is None or len(tasks) <= 1 or all(task[1] is None for task in tasks):
            results = [run_task(task) for task in tasks]
        else:
            pending: list[Future[ReadStats]] = []
            try:
                for task in tasks:
                    pending.append(self._pool.submit(run_task, task))
                results = [future.result() for future in pending]
            finally:
                # Workers must finish before the caller can overwrite or release the buffer.
                wait(pending)

        total = ReadStats()
        for task, result in zip(tasks, results):
            span, _, info, start, _, payload_start, _ = task
            total += result
            if not result.fallback_bytes:
                continue
            if self.config.strict_direct:
                raise OSError(errno.EIO, "short O_DIRECT read did not cover the extent", span.path)
            fallback_fd = self._fd(span.path, direct=False)
            assert fallback_fd is not None
            fallback_info = self._check_range_python(
                fallback_fd,
                span.path,
                span.file_offset + span.required_bytes,
                span.identity,
            )
            if (fallback_info.st_dev, fallback_info.st_ino) != (info.st_dev, info.st_ino):
                raise OSError(errno.ESTALE, "file changed before buffered fallback", span.path)
            begin = start + payload_start + result.direct_bytes
            end = begin + result.fallback_bytes
            while begin < end:
                with buffer[span.slot_offset + begin : span.slot_offset + end] as target:
                    count = _preadv(fallback_fd, [target], span.file_offset + begin)
                if not count:
                    raise OSError(
                        errno.EIO, "short buffered read did not cover the extent", span.path
                    )
                begin += count
            total += ReadStats(syscall_bytes=result.fallback_bytes)
        return total

    def read_into(
        self,
        source: RangeLike,
        destination: Union[memoryview, bytearray, mmap.mmap],
    ) -> ReadStats:
        """Copy only the requested bytes into an ordinary writable buffer."""
        if not isinstance(source, FileRange):
            source = FileRange(*source)
        with memoryview(destination) as raw:
            if not raw.c_contiguous:
                raise ValueError("destination must be writable, C-contiguous, and large enough")
            with raw.cast("B") as buffer:
                if buffer.readonly or len(buffer) < source.nbytes:
                    raise ValueError("destination must be writable and large enough")
                if not source.nbytes:
                    return self.read_aligned_into(source, buffer)
                align = self._alignment
                span_bytes = source.span_for(align)
                skew = source.skew_for(align)
                with mmap.mmap(-1, span_bytes + align - 1) as scratch, memoryview(scratch) as mem:
                    start = buffer_skew(mem, align)
                    with mem[start : start + span_bytes] as aligned:
                        stats = self.read_aligned_into(source, aligned)
                        buffer[: source.nbytes] = aligned[skew : skew + source.nbytes]
                        return stats

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._pool is not None:
                self._pool.shutdown()
            for fd in self._files.values():
                if fd is not None:
                    if self._native is not None:
                        self._native.close_fd(fd)
                    else:
                        os.close(fd)
            self._files.clear()
            if self._native is not None:
                self._native.close_ring()

    def __enter__(self) -> DirectReader:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
