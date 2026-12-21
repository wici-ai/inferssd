"""Tests for native libinferssd_io ctypes bridge, EngineResources discovery, and io_uring parity."""

from __future__ import annotations

import ctypes
import errno
import json
import mmap
import os
from pathlib import Path
from typing import Any, Optional

import pytest

from inferssd.configuration.settings import host_platform
from inferssd.diffusion import (
    ALIGNMENT,
    INFERSSD_IO_ABI_VERSION,
    Courier,
    CourierConfig,
    DirectIOConfig,
    DirectReader,
    FileRange,
    NativeIOBackend,
    NativeReadRequest,
    discover_native_io_library,
    parse_safetensors,
    plan_direct_spans,
    required_slot_bytes,
)
from inferssd.diffusion.command import probe_environment
from inferssd.launch.resources import (
    BUILDS,
    EngineResources,
    executable,
    io_library_path,
    read_resources,
    shared_library,
)


def _find_built_native_io_lib() -> Optional[Path]:
    env_override = os.environ.get("INFERSSD_IO_LIB")
    if env_override:
        candidate = Path(env_override)
        if candidate.is_file():
            return candidate
    repo_root = Path(__file__).resolve().parents[2]
    candidates = [
        repo_root / "build-ssd" / "bin" / "libinferssd_io.so",
        repo_root / "build-linux-cuda" / "bin" / "libinferssd_io.so",
        repo_root / "build-linux-cpu" / "bin" / "libinferssd_io.so",
        repo_root / "build" / "bin" / "libinferssd_io.so",
        repo_root / "build-macos-metal" / "bin" / "libinferssd_io.dylib",
        repo_root / "build-windows-llvm" / "bin" / "inferssd_io.dll",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def test_engine_resources_libraries_and_io_library_path(tmp_path: Path) -> None:
    plat = host_platform()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    server_name = executable(plat, "inferssd-server")
    server = bin_dir / server_name
    server.write_text("", encoding="utf-8")
    template = tmp_path / "template.jinja"
    template.write_text("", encoding="utf-8")
    io_lib = bin_dir / shared_library(plat, "inferssd_io")
    io_lib.write_text("", encoding="utf-8")

    # Descriptor without libraries remains valid and backwards-compatible.
    old_desc = tmp_path / "old-resources.json"
    old_desc.write_text(
        json.dumps(
            {
                "schema": "inferssd-engine 1",
                "binary": f"bin/{server_name}",
                "templates": {"default": "template.jinja"},
                "capabilities": {"settings": "inferssd-settings 1", "telemetry": 1},
            }
        ),
        encoding="utf-8",
    )
    old_res = read_resources(old_desc)
    assert old_res.libraries == ()
    # Falls back to sibling of resources.binary.
    found_sibling = io_library_path(plat, None, old_res, "", os.path.isfile)
    assert found_sibling == str(io_lib.resolve())

    # Descriptor with explicit libraries["io"] takes precedence over sibling.
    alt_lib = tmp_path / shared_library(plat, "custom_io")
    alt_lib.write_text("", encoding="utf-8")
    new_desc = tmp_path / "new-resources.json"
    new_desc.write_text(
        json.dumps(
            {
                "schema": "inferssd-engine 1",
                "binary": f"bin/{server_name}",
                "templates": {"default": "template.jinja"},
                "libraries": {"io": alt_lib.name},
                "capabilities": {"settings": "inferssd-settings 1", "telemetry": 1},
            }
        ),
        encoding="utf-8",
    )
    new_res = read_resources(new_desc)
    assert dict(new_res.libraries)["io"] == str(alt_lib.resolve())
    assert io_library_path(plat, None, new_res, "", os.path.isfile) == str(alt_lib.resolve())

    # Repo build directory fallback using host platform conventions.
    repo = tmp_path / "repo"
    build_lib = repo / BUILDS[plat][0] / "bin" / shared_library(plat, "inferssd_io")
    build_lib.parent.mkdir(parents=True)
    build_lib.write_text("", encoding="utf-8")
    assert io_library_path(plat, None, None, str(repo), os.path.isfile) == str(build_lib)

    # Cross-platform pure-string path resolution for linux, darwin, and windows.
    virtual_files = {
        "/opt/inferssd/bin/libinferssd_io.so",
        "/repo/build-macos-metal/bin/libinferssd_io.dylib",
        r"C:\inferssd\bin\inferssd_io.dll",
        r"C:\repo\build-windows-llvm\bin\inferssd_io.dll",
    }
    assert (
        io_library_path(
            "linux", "/opt/inferssd/bin/inferssd-server", None, "", virtual_files.__contains__
        )
        == "/opt/inferssd/bin/libinferssd_io.so"
    )
    assert (
        io_library_path("darwin", None, None, "/repo", virtual_files.__contains__)
        == "/repo/build-macos-metal/bin/libinferssd_io.dylib"
    )
    win_res = EngineResources(
        r"C:\inferssd\bin\inferssd-server.exe",
        (("default", r"C:\inferssd\template.jinja"),),
    )
    assert (
        io_library_path("windows", None, win_res, "", virtual_files.__contains__)
        == r"C:\inferssd\bin\inferssd_io.dll"
    )
    assert (
        io_library_path("windows", None, None, r"C:\repo", virtual_files.__contains__)
        == r"C:\repo\build-windows-llvm\bin\inferssd_io.dll"
    )

    # Platform shared library naming.
    assert shared_library("linux", "inferssd_io") == "libinferssd_io.so"
    assert shared_library("darwin", "inferssd_io") == "libinferssd_io.dylib"
    assert shared_library("windows", "inferssd_io") == "inferssd_io.dll"

    # Explicit EngineResources construction without libraries keeps default ().
    manual = EngineResources(str(server), (("default", str(template)),))
    assert manual.libraries == ()


def test_direct_io_config_backend_validation_and_missing_native(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert DirectIOConfig().io_backend == "native"
    with pytest.raises(ValueError, match="io_backend"):
        DirectIOConfig(io_backend="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="io_backend"):
        DirectIOConfig(io_backend="auto")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="native_lib_path"):
        DirectIOConfig(native_lib_path="")

    missing = str(tmp_path / "does_not_exist.so")
    assert discover_native_io_library(missing) is None
    with pytest.raises(FileNotFoundError):
        NativeIOBackend(missing, ring_depth=4)
    with pytest.raises(FileNotFoundError):
        DirectReader(DirectIOConfig(io_backend="native", native_lib_path=missing))

    # Default production path never silently falls back to Python when discovery fails.
    import inferssd.diffusion.direct_reader as dr_mod

    monkeypatch.setattr(dr_mod, "discover_native_io_library", lambda explicit=None: None)
    with pytest.raises(FileNotFoundError):
        DirectReader(DirectIOConfig())

    # Default production path surfaces ABI / ring init errors directly without fallback.
    monkeypatch.setattr(dr_mod, "discover_native_io_library", lambda explicit=None: "/fake/lib.so")

    def boom(path: str, *, ring_depth: int = 4) -> Any:
        raise RuntimeError("incompatible inferssd_io ABI version 99")

    monkeypatch.setattr(dr_mod, "NativeIOBackend", boom)
    with pytest.raises(RuntimeError, match="incompatible inferssd_io ABI version"):
        DirectReader(DirectIOConfig())


def test_native_io_abi_version_mismatch_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_lib = tmp_path / "fake.so"
    fake_lib.write_bytes(b"")

    class FakeFunc:
        argtypes: Any = None
        restype: Any = None

        def __init__(self, value: Any = 0) -> None:
            self._value = value

        def __call__(self, *args: Any) -> Any:
            return self._value

    class FakeCDLL:
        def __init__(self, path: str) -> None:
            self.path = path
            self.inferssd_io_abi_version = FakeFunc(INFERSSD_IO_ABI_VERSION + 99)
            for name in (
                "inferssd_io_backend_name",
                "inferssd_io_open_direct",
                "inferssd_io_open_buffered",
                "inferssd_io_close",
                "inferssd_io_is_direct",
                "inferssd_io_direct_alignment",
                "inferssd_io_file_identity_get",
                "inferssd_io_pread_some",
                "inferssd_io_ring_create",
                "inferssd_io_ring_destroy",
                "inferssd_io_ring_read_batch",
            ):
                setattr(self, name, FakeFunc(0))

    monkeypatch.setattr(ctypes, "CDLL", FakeCDLL)
    with pytest.raises(RuntimeError, match="incompatible inferssd_io ABI version"):
        NativeIOBackend(str(fake_lib), ring_depth=4)


def test_native_io_live_ring_and_reader_parity(tmp_path: Path) -> None:
    lib_path = _find_built_native_io_lib()
    if lib_path is None:
        pytest.skip("libinferssd_io shared library is not built in this environment")

    data = bytes((i * 13 + 7) % 251 for i in range(10 * ALIGNMENT + 317))
    path = tmp_path / "native_test.bin"
    path.write_bytes(data)

    # Probe reports the native backend cleanly.
    report = probe_environment(native_lib_path=str(lib_path))
    assert report["native_io_library"] == str(lib_path.resolve())
    assert report["native_io_backend"] in {"io_uring", "ioring", "overlapped", "pool"}
    assert report["native_io_error"] is None

    # Low-level NativeIOBackend verification.
    with NativeIOBackend(str(lib_path), ring_depth=4) as backend:
        assert backend.backend_name in {"io_uring", "ioring", "overlapped", "pool"}
        try:
            fd = backend.open_direct(path)
        except OSError as error:
            if error.errno in {errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP}:
                pytest.skip(f"filesystem does not support direct open: {error}")
            raise
        try:
            assert backend.is_direct(fd) is True
            assert backend.direct_alignment(fd) in {1, 512, 4096}
            ident = backend.file_identity(fd)
            assert ident.size == len(data)
            st = path.stat()
            assert ident.matches_posix((st.st_dev, st.st_ino))

            # Submit more requests than ring_depth=4 to exercise batch pipelining + unaligned EOF.
            num_pages = (len(data) + ALIGNMENT - 1) // ALIGNMENT
            assert num_pages > 4
            with mmap.mmap(-1, num_pages * ALIGNMENT) as buf, memoryview(buf) as view:
                base_addr = ctypes.addressof(ctypes.c_char.from_buffer(view))
                reqs = [
                    NativeReadRequest(
                        fd=fd,
                        offset=page * ALIGNMENT,
                        nbytes=ALIGNMENT,
                        dst_addr=base_addr + page * ALIGNMENT,
                        user_data=1000 + page,
                    )
                    for page in range(num_pages)
                ]
                completions = backend.read_batch(reqs)
                assert len(completions) == num_pages
                for page, comp in enumerate(completions):
                    assert comp.user_data == 1000 + page
                    expected_len = min(ALIGNMENT, len(data) - page * ALIGNMENT)
                    assert comp.res == expected_len
                assert view[: len(data)].tobytes() == data
        finally:
            backend.close(fd)

        # Buffered handle + pread_some.
        bfd = backend.open_buffered(path)
        try:
            assert backend.is_direct(bfd) is False
            out = bytearray(123)
            with memoryview(out) as view:
                got = backend.pread_some(bfd, view, 123, 777)
            assert got == 123
            assert bytes(out) == data[777 : 777 + 123]
        finally:
            backend.close(bfd)

    # High-level DirectReader native vs python parity + ESTALE check.
    ranges = {
        "a": FileRange(path, 13, 3 * ALIGNMENT + 50),
        "b": FileRange(path, 13 + 3 * ALIGNMENT + 50, 2 * ALIGNMENT + 7),
        "tail": FileRange(path, 8 * ALIGNMENT + 9, 2 * ALIGNMENT + 308),
    }
    spans = plan_direct_spans(ranges, max_span_bytes=4 * ALIGNMENT)
    slot_bytes = max(span.slot_offset + span.span_bytes for span in spans)

    native_cfg = DirectIOConfig(
        num_workers=2, chunk_bytes=2 * ALIGNMENT, io_backend="native", native_lib_path=str(lib_path)
    )
    python_cfg = DirectIOConfig(num_workers=2, chunk_bytes=2 * ALIGNMENT, io_backend="python")
    with (
        DirectReader(native_cfg) as native_reader,
        DirectReader(python_cfg) as python_reader,
        mmap.mmap(-1, slot_bytes) as buf_n,
        mmap.mmap(-1, slot_bytes) as buf_p,
        memoryview(buf_n) as view_n,
        memoryview(buf_p) as view_p,
    ):
        assert native_reader.active_backend.startswith("native:")
        stats_n = native_reader.read_spans_into(spans, view_n)
        stats_p = python_reader.read_spans_into(spans, view_p)
        assert stats_n == stats_p
        assert stats_n.fallback_bytes == 0
        assert stats_n.direct_bytes == sum(r.nbytes for r in ranges.values())
        for span in spans:
            for item in span.slices:
                nbytes = item.source.nbytes
                off = item.slot_offset
                assert view_n[off : off + nbytes].tobytes() == view_p[off : off + nbytes].tobytes()
                assert (
                    view_n[off : off + nbytes].tobytes()
                    == data[item.source.offset : item.source.offset + nbytes]
                )

        # ESTALE check when backing file is replaced after parsing metadata.
        st = path.stat()
        stale_range = FileRange(path, 0, 128, (st.st_dev, st.st_ino))
        replacement = tmp_path / "replacement.bin"
        replacement.write_bytes(data)
        replacement.replace(path)
        with DirectReader(native_cfg) as fresh_reader:
            with pytest.raises(OSError) as err:
                fresh_reader.read_into(stale_range, bytearray(128))
            assert err.value.errno == errno.ESTALE


def _save_torch_safetensors(tensors: dict[str, Any], path: Path) -> None:
    dtype_map = {
        "torch.bfloat16": "BF16",
        "torch.float16": "F16",
        "torch.float32": "F32",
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


def test_native_io_fallback_when_direct_open_unsupported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lib_path = _find_built_native_io_lib()
    if lib_path is None:
        pytest.skip("libinferssd_io shared library is not built in this environment")

    data = bytes((i * 19 + 5) % 251 for i in range(3 * ALIGNMENT + 77))
    path = tmp_path / "native_fallback.bin"
    path.write_bytes(data)

    def fail_direct(self: NativeIOBackend, p: Any) -> int:
        raise OSError(errno.EINVAL, "simulated direct unsupported", str(p))

    monkeypatch.setattr(NativeIOBackend, "open_direct", fail_direct)

    strict_cfg = DirectIOConfig(
        strict_direct=True, io_backend="native", native_lib_path=str(lib_path)
    )
    with DirectReader(strict_cfg) as reader:
        with pytest.raises(OSError) as err:
            reader.read_into((path, 17, ALIGNMENT + 55), bytearray(ALIGNMENT + 55))
        assert err.value.errno == errno.EINVAL

    fallback_cfg = DirectIOConfig(
        strict_direct=False, io_backend="native", native_lib_path=str(lib_path)
    )
    out = bytearray(ALIGNMENT + 55)
    with DirectReader(fallback_cfg) as reader:
        stats = reader.read_into((path, 17, ALIGNMENT + 55), out)
        assert bytes(out) == data[17 : 17 + ALIGNMENT + 55]
        assert stats.logical_bytes == ALIGNMENT + 55
        assert stats.direct_bytes == 0
        assert stats.fallback_bytes == ALIGNMENT + 55
        assert stats.syscall_bytes == ALIGNMENT + 55


def test_native_io_live_cuda_courier(tmp_path: Path) -> None:
    lib_path = _find_built_native_io_lib()
    if lib_path is None:
        pytest.skip("libinferssd_io shared library is not built in this environment")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU is unavailable")

    gen = torch.Generator(device="cpu").manual_seed(99)
    flat = {
        f"layers.{layer}.w": torch.randn((256, 256), dtype=torch.bfloat16, generator=gen)
        for layer in range(4)
    }
    shard = tmp_path / "native_cuda.safetensors"
    _save_torch_safetensors(flat, shard)
    manifest = parse_safetensors(shard)
    specs = [{"w": manifest[f"layers.{layer}.w"]} for layer in range(4)]
    slot_bytes = max(required_slot_bytes(s, coalesce=True) for s in specs)

    config = CourierConfig(
        slot_bytes=slot_bytes,
        direct_io=DirectIOConfig(
            num_workers=2,
            strict_direct=True,
            io_backend="native",
            native_lib_path=str(lib_path),
        ),
        mode="tensor_pipeline",
        prefetch_depth=2,
        preallocate_gpu_slots=True,
        device="cuda:0",
        coalesce_reads=True,
    )
    with Courier(config) as courier:
        assert courier.active_io_backend.startswith("native:")
        transfers = [courier.prefetch(0, specs[0]), courier.prefetch(1, specs[1])]
        for layer in range(4):
            if layer + 2 < 4:
                transfers.append(courier.prefetch(layer + 2, specs[layer + 2]))
            weights = courier.collect(layer)
            ref = flat[f"layers.{layer}.w"]
            got = weights["w"].cpu()
            assert torch.equal(got.view(torch.uint8), ref.view(torch.uint8))
            stats = transfers[layer].telemetry(wait=True)
            assert stats.fallback_bytes == 0
            assert stats.direct_bytes == stats.logical_bytes
            assert stats.h2d_gpu_ms is not None and stats.h2d_gpu_ms > 0.0
            courier.release(layer)
    torch.cuda.synchronize()


def test_read_spans_into_rejects_invalid_bounds_without_issuing_native_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F5: Invalid ReadSpan offsets/lengths/payload intervals fail before any native request."""
    import inferssd.diffusion.direct_reader as dr_mod
    from inferssd.diffusion import ReadSpan, buffer_skew

    calls: list[str] = []

    class _RecordingNativeBackend:
        backend_name = "recording"
        library_path = "/stub/libinferssd_io"

        def __init__(self, path: str, *, ring_depth: int) -> None:
            pass

        def open_direct(self, path: Any) -> int:
            calls.append("open_direct")
            return 10

        def open_buffered(self, path: Any) -> int:
            calls.append("open_buffered")
            return 11

        def close_fd(self, fd: int) -> None:
            pass

        def close_ring(self) -> None:
            pass

        def read_batch(self, requests: Any) -> list[Any]:
            calls.append("read_batch")
            return []

        def pread_some(self, fd: int, dst: Any, nbytes: int, offset: int) -> int:
            calls.append("pread_some")
            return 0

    monkeypatch.setattr(dr_mod, "discover_native_io_library", lambda explicit=None: "/stub/io.so")
    monkeypatch.setattr(dr_mod, "NativeIOBackend", _RecordingNativeBackend)

    target_path = str(tmp_path / "dummy.bin")
    raw = bytearray(3 * ALIGNMENT)
    mem = memoryview(raw)
    skew = buffer_skew(mem, ALIGNMENT)
    aligned = mem[skew : skew + ALIGNMENT]

    invalid_spans = [
        # Negative aligned slot_offset (previously escaped max(slot_offset + span_bytes) <= len)
        ReadSpan(target_path, 0, ALIGNMENT, -ALIGNMENT, 0, ALIGNMENT),
        # Negative file_offset
        ReadSpan(target_path, -ALIGNMENT, ALIGNMENT, 0, 0, ALIGNMENT),
        # Negative span_bytes
        ReadSpan(target_path, 0, -ALIGNMENT, 0, 0, 0),
        # Invalid payload interval: negative start, inverted, or beyond span_bytes
        ReadSpan(target_path, 0, ALIGNMENT, 0, -1, 100),
        ReadSpan(target_path, 0, ALIGNMENT, 0, 200, 100),
        ReadSpan(target_path, 0, ALIGNMENT, 0, 0, ALIGNMENT + 1),
        # Overflowing destination end
        ReadSpan(target_path, 0, 2 * ALIGNMENT, 0, 0, ALIGNMENT),
        # Misaligned offset
        ReadSpan(target_path, 512, ALIGNMENT, 0, 0, ALIGNMENT),
    ]

    with DirectReader(DirectIOConfig(io_backend="native")) as reader:
        for bad in invalid_spans:
            with pytest.raises(ValueError):
                reader.read_spans_into([bad], aligned)
        # Readonly and non-contiguous destinations also fail before any native call.
        valid = ReadSpan(target_path, 0, ALIGNMENT, 0, 0, ALIGNMENT)
        with pytest.raises(ValueError):
            reader.read_spans_into([valid], aligned.toreadonly())
        with pytest.raises(ValueError):
            reader.read_spans_into([valid], mem[skew : skew + 2 * ALIGNMENT : 2])

    assert calls == []


def test_native_pread_some_rejects_short_readonly_and_strided_memoryviews(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F5: NativeIOBackend.pread_some validates writable contiguous capacity before C ABI call."""
    fake_lib = tmp_path / "fake.so"
    fake_lib.write_bytes(b"")
    abi_calls: list[tuple[Any, ...]] = []

    class _FakeFunc:
        argtypes: Any = None
        restype: Any = None

        def __init__(self, value: Any = 0, *, record: bool = False) -> None:
            self._value = value
            self._record = record

        def __call__(self, *args: Any) -> Any:
            if self._record:
                abi_calls.append(args)
            return self._value

    class _FakeCDLL:
        def __init__(self, path: str) -> None:
            self.inferssd_io_abi_version = _FakeFunc(INFERSSD_IO_ABI_VERSION)
            self.inferssd_io_ring_create = _FakeFunc(0x1234)
            self.inferssd_io_backend_name = _FakeFunc(b"stub")
            self.inferssd_io_pread_some = _FakeFunc(8, record=True)
            for name in (
                "inferssd_io_open_direct",
                "inferssd_io_open_buffered",
                "inferssd_io_close",
                "inferssd_io_is_direct",
                "inferssd_io_direct_alignment",
                "inferssd_io_file_identity_get",
                "inferssd_io_ring_destroy",
                "inferssd_io_ring_read_batch",
            ):
                setattr(self, name, _FakeFunc(0))

    monkeypatch.setattr(ctypes, "CDLL", _FakeCDLL)
    with NativeIOBackend(str(fake_lib), ring_depth=4) as backend:
        # 16-byte read into an 8-byte memoryview must fail with zero ABI calls.
        with pytest.raises(ValueError, match="too small"):
            backend.pread_some(3, memoryview(bytearray(8)), 16, 0)
        # Readonly memoryview must fail with zero ABI calls.
        with pytest.raises(ValueError, match="writable"):
            backend.pread_some(3, memoryview(b"01234567"), 8, 0)
        # Non-contiguous strided memoryview must fail with zero ABI calls.
        with pytest.raises(ValueError, match="C-contiguous"):
            backend.pread_some(3, memoryview(bytearray(32))[::2], 8, 0)
        assert abi_calls == []
        # Valid 8-byte read into an 8-byte writable contiguous memoryview succeeds.
        assert backend.pread_some(3, memoryview(bytearray(8)), 8, 0) == 8
        assert len(abi_calls) == 1


def test_native_file_identity_128bit_windows_matching_and_stale_detection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F8: NativeFileIdentity compares full 128-bit Windows file IDs and catches high-word drift."""
    import inferssd.diffusion.direct_reader as dr_mod
    from inferssd.diffusion import NativeCompletion, NativeFileIdentity

    dev = 42
    full_ino = (1 << 64) | 123
    same = NativeFileIdentity(
        device=dev, id_lo=123, id_hi=1, size=ALIGNMENT, mtime_ns=0, ctime_ns=0
    )
    changed_hi = NativeFileIdentity(
        device=dev, id_lo=123, id_hi=2, size=ALIGNMENT, mtime_ns=0, ctime_ns=0
    )
    changed_lo = NativeFileIdentity(
        device=dev, id_lo=124, id_hi=1, size=ALIGNMENT, mtime_ns=0, ctime_ns=0
    )
    assert same.matches_posix((dev, full_ino)) is True
    assert changed_hi.matches_posix((dev, full_ino)) is False
    assert changed_lo.matches_posix((dev, full_ino)) is False

    # End-to-end DirectReader check: unchanged 128-bit manifest passes; changed id_hi raises ESTALE.
    current_identity = same
    payload = bytes((i * 7) % 251 for i in range(ALIGNMENT))
    shard = tmp_path / "win128.bin"
    shard.write_bytes(payload)

    class _Win128NativeBackend:
        backend_name = "ioring"
        library_path = "/stub/inferssd_io.dll"

        def __init__(self, path: str, *, ring_depth: int) -> None:
            pass

        def open_direct(self, path: Any) -> int:
            return 7

        def open_buffered(self, path: Any) -> int:
            return 8

        def close_fd(self, fd: int) -> None:
            pass

        def close_ring(self) -> None:
            pass

        def file_identity(self, fd: int) -> NativeFileIdentity:
            return current_identity

        def read_batch(self, requests: Any) -> list[NativeCompletion]:
            out: list[NativeCompletion] = []
            for req in requests:
                ctypes.memmove(
                    req.dst_addr, payload[req.offset : req.offset + req.nbytes], req.nbytes
                )
                out.append(NativeCompletion(req.user_data, req.nbytes, 0))
            return out

    monkeypatch.setattr(dr_mod, "discover_native_io_library", lambda explicit=None: "/stub/io.dll")
    monkeypatch.setattr(dr_mod, "NativeIOBackend", _Win128NativeBackend)

    out = bytearray(128)
    fr = FileRange(shard, 16, 128, _identity=(dev, full_ino))
    with DirectReader(DirectIOConfig(io_backend="native")) as reader:
        stats = reader.read_into(fr, out)
        assert stats.logical_bytes == 128
        assert bytes(out) == payload[16:144]

        current_identity = changed_hi
        with pytest.raises(OSError) as err:
            reader.read_into(fr, out)
        assert err.value.errno == errno.ESTALE
