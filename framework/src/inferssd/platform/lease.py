"""Pass the existing flock open-file-description to the finite-scope worker.

No second lock acquisition and no lock inode replacement. Parent and worker must
both close their copies before the cooperating device lock can be released.
"""

from __future__ import annotations

import array
import os
import socket
import struct
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Optional, TypedDict

if sys.platform != "win32":
    import fcntl
else:
    fcntl: Any = None

CORE_API_VERSION = 1


class Peer(TypedDict):
    pid: int
    uid: int
    gid: int
    cgroup: Optional[str]


def peer_identity(connection: socket.socket) -> tuple[int, int, int]:
    if sys.platform == "darwin":
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
        getpeereid = libc.getpeereid
        getpeereid.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint),
            ctypes.POINTER(ctypes.c_uint),
        ]
        getpeereid.restype = ctypes.c_int
        uid, gid = ctypes.c_uint(), ctypes.c_uint()
        if getpeereid(connection.fileno(), ctypes.byref(uid), ctypes.byref(gid)):
            raise OSError(ctypes.get_errno(), "getpeereid failed")
        # Darwin SOL_LOCAL / LOCAL_PEERPID: kernel supplied peer process ID.
        pid = connection.getsockopt(0, 2)
        return pid, uid.value, gid.value
    pid, uid, gid = struct.unpack(
        "3i", connection.getsockopt(socket.SOL_SOCKET, getattr(socket, "SO_PEERCRED"), 12)
    )
    return int(pid), int(uid), int(gid)


class LeaseServer:
    def __init__(self, lock_fd: int, unit: Optional[str] = None) -> None:
        af_unix: Optional[int] = getattr(socket, "AF_UNIX", None)
        if af_unix is None:
            raise OSError("POSIX Unix-socket leases exist only on POSIX platforms")
        self.lock_fd = lock_fd
        self.unit = unit
        self.directory = tempfile.TemporaryDirectory(prefix="inferssd-native-lease-", dir="/tmp")
        self.path = str(Path(self.directory.name) / "lease.sock")
        self.listener = socket.socket(af_unix, socket.SOCK_STREAM)
        self.listener.bind(self.path)
        self.listener.listen(1)
        self.listener.setblocking(False)
        self.connection: Optional[socket.socket] = None
        self.peer: Optional[Peer] = None
        self.expected_pid: Optional[int] = None

    def poll(self) -> None:
        if self.connection is not None:
            return
        getuid: Optional[Callable[[], int]] = getattr(os, "getuid", None)
        scm_rights: Optional[int] = getattr(socket, "SCM_RIGHTS", None)
        if getuid is None or scm_rights is None:
            raise OSError("POSIX Unix-socket leases exist only on POSIX platforms")
        try:
            connection, _ = self.listener.accept()
        except BlockingIOError:
            return
        try:
            pid, uid, gid = peer_identity(connection)
            if uid != getuid():
                raise RuntimeError("lock lease requested by foreign uid")
            group = None
            if self.unit is not None:
                group = Path(f"/proc/{pid}/cgroup").read_text()
                if not group.strip().endswith("/" + self.unit):
                    raise RuntimeError("lock lease peer is not in the exact owned scope")
            elif pid != self.expected_pid:
                raise RuntimeError("lock lease peer is not the exact owned worker")
            # Parent was already holding flock before creating the scope.
            # SCM_RIGHTS duplicates that open-file-description in the worker.
            sendmsg: Optional[Callable[[Sequence[bytes], Sequence[tuple[int, int, Any]]], int]] = (
                getattr(connection, "sendmsg", None)
            )
            if sendmsg is None:
                raise OSError("POSIX Unix-socket leases exist only on POSIX platforms")
            sent = sendmsg(
                [b"L"], [(socket.SOL_SOCKET, scm_rights, array.array("i", [self.lock_fd]))]
            )
            if sent != 1:
                raise RuntimeError("lock lease transfer incomplete")
            self.connection = connection
            self.peer = {"pid": pid, "uid": uid, "gid": gid, "cgroup": group}
        except BaseException:
            connection.close()
            raise

    def close(self) -> None:
        if self.connection:
            self.connection.close()
            self.connection = None
        self.listener.close()
        self.directory.cleanup()


class Lease:
    def __init__(
        self,
        path: str,
        lock_path: Optional[str] = None,
        expected_identity: Optional[tuple[int, int]] = None,
    ) -> None:
        af_unix: Optional[int] = getattr(socket, "AF_UNIX", None)
        cmsg_space: Optional[Callable[[int], int]] = getattr(socket, "CMSG_SPACE", None)
        scm_rights: Optional[int] = getattr(socket, "SCM_RIGHTS", None)
        if af_unix is None or cmsg_space is None or scm_rights is None or fcntl is None:
            raise OSError("POSIX Unix-socket leases exist only on POSIX platforms")
        self.connection = socket.socket(af_unix, socket.SOCK_STREAM)
        self.fd: Optional[int] = None
        try:
            self.connection.settimeout(10)
            self.connection.connect(path)
            recvmsg: Optional[
                Callable[[int, int], tuple[bytes, list[tuple[int, int, bytes]], int, Any]]
            ] = getattr(self.connection, "recvmsg", None)
            if recvmsg is None:
                raise OSError("POSIX Unix-socket leases exist only on POSIX platforms")
            message, control, flags, _ = recvmsg(1, cmsg_space(array.array("i").itemsize))
            descriptors = array.array("i")
            for level, kind, data in control:
                if level == socket.SOL_SOCKET and kind == scm_rights:
                    descriptors.frombytes(data[: len(data) - len(data) % descriptors.itemsize])
            if message != b"L" or flags & socket.MSG_CTRUNC or len(descriptors) != 1:
                for fd in descriptors:
                    os.close(fd)
                raise RuntimeError("invalid lock lease transfer")
            self.fd = descriptors[0]
            got = os.fstat(self.fd)
            if expected_identity is None:
                if lock_path is None:
                    raise ValueError("lock_path or expected_identity is required")
                expected = Path(lock_path).stat()
                expected_identity = (expected.st_dev, expected.st_ino)
            if (got.st_dev, got.st_ino) != expected_identity:
                raise RuntimeError("lock lease inode differs")
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.connection.setblocking(False)
        except BaseException:
            self.close()
            raise

    def check(self) -> None:
        try:
            data = self.connection.recv(1, socket.MSG_PEEK)
        except BlockingIOError:
            return
        if data == b"":
            raise InterruptedError("controller connection lost; cleanup while retaining lock lease")
        raise RuntimeError("unexpected controller lease message")

    def close(self) -> None:
        self.connection.close()
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
