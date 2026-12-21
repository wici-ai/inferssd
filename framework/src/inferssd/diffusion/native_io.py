"""Lazy ctypes binding to InferSSD's native direct-I/O and read-ring library."""

from __future__ import annotations

import ctypes
import errno
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Union

from inferssd.configuration.settings import host_platform
from inferssd.launch.resources import (
    EngineResources,
    installed_resources,
    io_library_path,
    read_resources,
)

INFERSSD_IO_ABI_VERSION = 1


@dataclass(frozen=True)
class NativeFileIdentity:
    """File identity returned by inferssd_io_file_identity_get."""

    device: int
    id_lo: int
    id_hi: int
    size: int
    mtime_ns: int
    ctime_ns: int

    def matches_posix(self, identity: tuple[int, int]) -> bool:
        full_id = (self.id_hi << 64) | self.id_lo
        return self.device == identity[0] and full_id == identity[1]

    def key(self) -> tuple[int, int, int]:
        return (self.device, self.id_lo, self.id_hi)


@dataclass(frozen=True)
class NativeReadRequest:
    """One aligned or buffered read request submitted in a native ring batch."""

    fd: int
    offset: int
    nbytes: int
    dst_addr: int
    user_data: int = 0


@dataclass(frozen=True)
class NativeCompletion:
    """One completion aligned 1:1 with the submitted NativeReadRequest."""

    user_data: int
    res: int
    flags: int


class _FileIdentityC(ctypes.Structure):
    _fields_ = [
        ("device", ctypes.c_uint64),
        ("id_lo", ctypes.c_uint64),
        ("id_hi", ctypes.c_uint64),
        ("size", ctypes.c_uint64),
        ("mtime_ns", ctypes.c_int64),
        ("ctime_ns", ctypes.c_int64),
    ]


class _ReadReqC(ctypes.Structure):
    _fields_ = [
        ("fd", ctypes.c_int32),
        ("_pad", ctypes.c_uint32),
        ("offset", ctypes.c_uint64),
        ("nbytes", ctypes.c_uint64),
        ("dst", ctypes.c_void_p),
        ("user_data", ctypes.c_uint64),
    ]


class _CompletionC(ctypes.Structure):
    _fields_ = [
        ("user_data", ctypes.c_uint64),
        ("res", ctypes.c_int64),
        ("flags", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
    ]


def _buffer_address(target: Union[int, memoryview], nbytes: Optional[int] = None) -> int:
    if isinstance(target, int):
        if target <= 0 and (nbytes is None or nbytes > 0):
            raise ValueError("destination address must be positive")
        return target
    if not isinstance(target, memoryview):
        raise TypeError("destination must be a writable C-contiguous memoryview or address")
    if target.readonly:
        raise ValueError("destination buffer must be writable")
    if not target.c_contiguous:
        raise ValueError("destination buffer must be C-contiguous")
    if nbytes is not None and nbytes > target.nbytes:
        raise ValueError(f"destination buffer too small: need {nbytes} bytes, got {target.nbytes}")
    with target.cast("B") as byte_view:
        return ctypes.addressof(ctypes.c_char.from_buffer(byte_view))


def _os_error(code: int, message: str, path: Optional[str] = None) -> OSError:
    err = code if code > 0 else errno.EIO
    text = os.strerror(err) if err > 0 else message
    if path is not None:
        return OSError(err, text, path)
    return OSError(err, text)


def discover_native_io_library(
    explicit_path: Optional[str] = None,
    *,
    resources_path: Optional[Path] = None,
    repo: Optional[str] = None,
) -> Optional[str]:
    """Locate libinferssd_io without loading it.

    Resolution order: explicit_path, EngineResources.libraries["io"], sibling of
    EngineResources.binary, then known checkout build directories when repo is given.
    """
    if explicit_path is not None:
        candidate = os.path.abspath(explicit_path)
        return candidate if os.path.isfile(candidate) else None

    resources: Optional[EngineResources] = None
    descriptor = resources_path if resources_path is not None else installed_resources()
    if descriptor.is_file():
        try:
            resources = read_resources(descriptor)
        except (OSError, ValueError):
            resources = None

    return io_library_path(
        host_platform(),
        binary=None,
        resources=resources,
        repo=repo or "",
        is_file=os.path.isfile,
    )


def _bind_abi(lib: Any) -> None:
    lib.inferssd_io_abi_version.argtypes = []
    lib.inferssd_io_abi_version.restype = ctypes.c_uint32

    lib.inferssd_io_backend_name.argtypes = [ctypes.c_void_p]
    lib.inferssd_io_backend_name.restype = ctypes.c_char_p

    lib.inferssd_io_open_direct.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_int32)]
    lib.inferssd_io_open_direct.restype = ctypes.c_int32

    lib.inferssd_io_open_buffered.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_int32)]
    lib.inferssd_io_open_buffered.restype = ctypes.c_int32

    lib.inferssd_io_close.argtypes = [ctypes.c_int32]
    lib.inferssd_io_close.restype = None

    lib.inferssd_io_is_direct.argtypes = [ctypes.c_int32]
    lib.inferssd_io_is_direct.restype = ctypes.c_int32

    lib.inferssd_io_direct_alignment.argtypes = [ctypes.c_int32]
    lib.inferssd_io_direct_alignment.restype = ctypes.c_uint64

    lib.inferssd_io_file_identity_get.argtypes = [
        ctypes.c_int32,
        ctypes.POINTER(_FileIdentityC),
    ]
    lib.inferssd_io_file_identity_get.restype = ctypes.c_int32

    lib.inferssd_io_pread_some.argtypes = [
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
    ]
    lib.inferssd_io_pread_some.restype = ctypes.c_int64

    lib.inferssd_io_ring_create.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_int32)]
    lib.inferssd_io_ring_create.restype = ctypes.c_void_p

    lib.inferssd_io_ring_destroy.argtypes = [ctypes.c_void_p]
    lib.inferssd_io_ring_destroy.restype = None

    lib.inferssd_io_ring_read_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_ReadReqC),
        ctypes.c_uint32,
        ctypes.POINTER(_CompletionC),
    ]
    lib.inferssd_io_ring_read_batch.restype = ctypes.c_int32


class NativeIOBackend:
    """Thin ctypes owner for libinferssd_io handles and an OS read ring."""

    def __init__(self, library_path: str, *, ring_depth: int) -> None:
        if type(ring_depth) is not int or ring_depth < 1:
            raise ValueError("ring_depth must be a positive integer")
        resolved = os.path.abspath(library_path)
        if not os.path.isfile(resolved):
            raise FileNotFoundError(errno.ENOENT, "native direct-I/O library not found", resolved)
        lib = ctypes.CDLL(resolved)
        _bind_abi(lib)
        version = int(lib.inferssd_io_abi_version())
        if version != INFERSSD_IO_ABI_VERSION:
            raise RuntimeError(
                f"incompatible inferssd_io ABI version {version}; "
                f"expected {INFERSSD_IO_ABI_VERSION}"
            )
        err = ctypes.c_int32(0)
        ring = lib.inferssd_io_ring_create(ring_depth, ctypes.byref(err))
        if not ring:
            raise _os_error(int(err.value), "failed to initialize native read ring")
        self.library_path = resolved
        self.ring_depth = ring_depth
        self._lib: Any = lib
        self._ring: Optional[int] = int(ring)
        raw_name = lib.inferssd_io_backend_name(self._ring)
        self._backend_name = raw_name.decode("utf-8") if raw_name else "unknown"

    @property
    def backend_name(self) -> str:
        return self._backend_name

    @property
    def closed(self) -> bool:
        return self._ring is None

    def open_direct(self, path: Union[str, os.PathLike[str]]) -> int:
        text = os.fspath(path)
        err = ctypes.c_int32(0)
        fd = int(self._lib.inferssd_io_open_direct(text.encode("utf-8"), ctypes.byref(err)))
        if fd < 0:
            raise _os_error(int(err.value), "direct open failed", text)
        return fd

    def open_buffered(self, path: Union[str, os.PathLike[str]]) -> int:
        text = os.fspath(path)
        err = ctypes.c_int32(0)
        fd = int(self._lib.inferssd_io_open_buffered(text.encode("utf-8"), ctypes.byref(err)))
        if fd < 0:
            raise _os_error(int(err.value), "buffered open failed", text)
        return fd

    def close_fd(self, fd: int) -> None:
        if fd >= 0:
            self._lib.inferssd_io_close(int(fd))

    def close_ring(self) -> None:
        ring = self._ring
        if ring is not None:
            self._ring = None
            self._lib.inferssd_io_ring_destroy(ring)

    def close(self, fd: Optional[int] = None) -> None:
        """Close a file descriptor when fd is given, or destroy the read ring otherwise."""
        if fd is not None:
            self.close_fd(fd)
        else:
            self.close_ring()

    def is_direct(self, fd: int) -> bool:
        return bool(self._lib.inferssd_io_is_direct(int(fd)))

    def direct_alignment(self, fd: int) -> int:
        return int(self._lib.inferssd_io_direct_alignment(int(fd)))

    def file_identity(self, fd: int) -> NativeFileIdentity:
        ident = _FileIdentityC()
        rc = int(self._lib.inferssd_io_file_identity_get(int(fd), ctypes.byref(ident)))
        if rc < 0:
            raise _os_error(-rc, "file identity query failed")
        return NativeFileIdentity(
            device=int(ident.device),
            id_lo=int(ident.id_lo),
            id_hi=int(ident.id_hi),
            size=int(ident.size),
            mtime_ns=int(ident.mtime_ns),
            ctime_ns=int(ident.ctime_ns),
        )

    def pread_some(self, fd: int, dst: Union[int, memoryview], nbytes: int, offset: int) -> int:
        if type(nbytes) is not int or type(offset) is not int or nbytes < 0 or offset < 0:
            raise ValueError("pread_some offset and nbytes must be nonnegative integers")
        if isinstance(dst, memoryview):
            if dst.readonly:
                raise ValueError("destination buffer must be writable")
            if not dst.c_contiguous:
                raise ValueError("destination buffer must be C-contiguous")
            if nbytes > dst.nbytes:
                raise ValueError(
                    f"destination buffer too small: need {nbytes} bytes, got {dst.nbytes}"
                )
        elif not isinstance(dst, int):
            raise TypeError("destination must be a writable C-contiguous memoryview or address")
        if nbytes == 0:
            return 0
        addr = _buffer_address(dst, nbytes)
        res = int(
            self._lib.inferssd_io_pread_some(
                int(fd), ctypes.c_void_p(addr), int(nbytes), int(offset)
            )
        )
        if res < 0:
            raise _os_error(-res, "native pread_some failed")
        return res

    def read_batch(self, requests: Sequence[NativeReadRequest]) -> list[NativeCompletion]:
        ring = self._ring
        if ring is None:
            raise RuntimeError("native I/O ring is closed")
        count = len(requests)
        if count == 0:
            return []
        req_array = (_ReadReqC * count)()
        for index, req in enumerate(requests):
            if req.offset < 0 or req.nbytes < 0:
                raise ValueError("native read request offset and nbytes must be nonnegative")
            if req.nbytes > 0 and req.dst_addr <= 0:
                raise ValueError("native read request destination address must be positive")
            req_array[index].fd = int(req.fd)
            req_array[index]._pad = 0
            req_array[index].offset = int(req.offset)
            req_array[index].nbytes = int(req.nbytes)
            req_array[index].dst = ctypes.c_void_p(int(req.dst_addr))
            req_array[index].user_data = int(req.user_data)
        comp_array = (_CompletionC * count)()
        rc = int(self._lib.inferssd_io_ring_read_batch(ring, req_array, count, comp_array))
        if rc < 0:
            raise _os_error(-rc, "native ring batch read failed")
        return [
            NativeCompletion(
                user_data=int(comp_array[i].user_data),
                res=int(comp_array[i].res),
                flags=int(comp_array[i].flags),
            )
            for i in range(count)
        ]

    def __enter__(self) -> NativeIOBackend:
        return self

    def __exit__(self, *_: object) -> None:
        self.close_ring()

    def __del__(self) -> None:
        try:
            self.close_ring()
        except Exception:
            pass
