#!/usr/bin/env python3
"""Convert a local MXFP4 Ergo snapshot to GGUF using bounded tensor reads."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import io
import json
import logging
from math import prod
import os
from pathlib import Path
import shutil
import sys
from typing import Callable, Iterator

import numpy as np
import torch

from convert_hf_to_gguf import ErgoModel, ModelBase, gguf
from gguf.gguf_writer import TensorInfo, WriterState
from gguf.utility import LocalTensor

LOG = logging.getLogger("ergo-streaming")
RAW_DTYPES = {"BF16": "<u2", "F32": "<f4", "F16": "<f2", "U8": "u1", "F8_E8M0": "u1"}


@dataclass
class RowWindows:
    count: int
    rows_per_window: int
    load: Callable[[int, int], np.ndarray]

    def __iter__(self) -> Iterator[np.ndarray]:
        for first in range(0, self.count, self.rows_per_window):
            yield self.load(first, min(self.rows_per_window, self.count - first))


def read_rows(source: LocalTensor, first: int, count: int) -> np.ndarray:
    width = source.shape[-1]
    dtype = np.dtype(RAW_DTYPES[source.dtype])
    offset = source.data_range.offset + first * width * dtype.itemsize
    values = np.fromfile(source.data_range.filename, dtype, count=count * width, offset=offset)
    if values.size != count * width:
        raise OSError(f"short tensor read in {source.data_range.filename} at byte {offset}")
    return values.reshape(count, width)


def as_float(data: np.ndarray, source: LocalTensor) -> np.ndarray:
    if source.dtype == "BF16":
        return torch.from_numpy(data).view(torch.bfloat16).float().numpy()
    return data


class StreamingErgo(ErgoModel):
    model_arch = ErgoModel.model_arch

    def __init__(self, source: Path, output: Path, split_size: int, tile_size: int):
        hparams = ModelBase.load_hparams(source, False)
        if ("ErgoForCausalLM" not in hparams.get("architectures", ())
                or (hparams.get("quantization_config") or {}).get("quant_method") != "mxfp4"
                or not ModelBase.get_model_part_names(source, "model", ".safetensors")):
            raise ValueError("expected a local Ergo MXFP4 Safetensors snapshot")
        self.tile_size = tile_size
        self.sources: dict[Callable[[], torch.Tensor], LocalTensor] = {}
        self.input_files: dict[Path, dict[str, int]] = {}
        self.windows: dict[str, RowWindows] = {}
        super().__init__(source, gguf.LlamaFileType.MOSTLY_BF16, output,
                         hparams=hparams, split_max_size=split_size)

    def lazy_local_tensor(self, tensor: LocalTensor) -> Callable[[], torch.Tensor]:
        path, offset, size = tensor.data_range.filename, tensor.data_range.offset, tensor.data_range.size
        if path not in self.input_files:
            self.input_files[path] = identity(path)
        if tensor.dtype not in RAW_DTYPES:
            raise ValueError(f"unsupported source tensor dtype {tensor.dtype} in {path} at byte {offset}")
        itemsize = np.dtype(RAW_DTYPES[tensor.dtype]).itemsize
        if offset < 0 or size <= 0 or size != prod(tensor.shape) * itemsize or offset + size > self.input_files[path]["size"]:
            raise ValueError(f"invalid tensor range or incomplete source file: {path} at byte {offset}")
        loader = super().lazy_local_tensor(tensor)
        self.sources[loader] = tensor
        return loader

    def _add_mxfp4_experts(self, name: str, packed: Callable[[], torch.Tensor], scale: Callable[[], torch.Tensor]) -> None:
        weights, scales = self.sources[packed], self.sources[scale]
        if (len(weights.shape) != 3 or weights.dtype != "U8" or scales.dtype not in ("U8", "F8_E8M0")
                or weights.shape[-1] % 16 or scales.shape != (*weights.shape[:-1], weights.shape[-1] // 16)):
            raise ValueError(f"unsupported MXFP4 tensor layout for {name}")

        def load(first: int, count: int) -> np.ndarray:
            p = torch.from_numpy(read_rows(weights, first, count))
            s = torch.from_numpy(read_rows(scales, first, count))
            return self.repack_mxfp4_blocks(p, s)

        self.windows[name] = RowWindows(prod(weights.shape[:-1]), max(1, self.tile_size // weights.shape[-1]), load)
        super()._add_mxfp4_experts(name, packed, scale)

    def transposed_rows(self, source: LocalTensor, first: int, count: int) -> np.ndarray:
        height, width = source.shape
        dtype = np.dtype(RAW_DTYPES[source.dtype])
        tile = np.empty((count, height), dtype=dtype)
        # Map one source stripe at a time to keep the working set bounded even
        # when an output row draws a column from every page of the source.
        stride = width * dtype.itemsize
        stripe_rows = max(1, self.tile_size // stride)
        for start in range(0, height, stripe_rows):
            end = min(start + stripe_rows, height)
            stripe = np.memmap(source.data_range.filename, dtype=dtype, mode="r",
                               offset=source.data_range.offset + start * stride, shape=(end - start, width))
            tile[:, start:end] = stripe[:, first:first + count].T
            del stripe
        return as_float(tile, source)

    def modify_tensors(self, data_torch: torch.Tensor, name: str, bid: int | None) -> Iterator[tuple[str, torch.Tensor]]:
        source = self.sources[self.model_tensors[name]]
        native = super().modify_tensors(data_torch, name, bid)
        if source.data_range.size <= self.tile_size:
            yield from native
            return
        if len(source.shape) != 2 or source.dtype not in ("BF16", "F32", "F16"):
            raise ValueError(f"no bounded transform for {name}: {source.dtype} {source.shape}")

        (output_name, planned), = native
        transpose = name.endswith(self.TRANSPOSED_MATRICES)
        shape = source.shape[::-1] if transpose else source.shape
        if output_name != self.map_tensor_name(name) or tuple(planned.shape) != shape:
            raise ValueError(f"unexpected native Ergo transform for {name}")
        height, width = shape

        def load(first: int, count: int) -> np.ndarray:
            if transpose:
                return self.transposed_rows(source, first, count)
            return as_float(read_rows(source, first, count), source)

        self.windows[output_name] = RowWindows(height, max(1, self.tile_size // (width * 4)), load)
        yield output_name, planned

    def payload(self, name: str, info: TensorInfo) -> Iterator[np.ndarray]:
        if name not in self.windows:
            yield gguf.LazyNumpyTensor.to_eager(info.tensor)
            return
        for data in self.windows[name]:
            yield data if info.dtype is gguf.GGMLQuantizationType.MXFP4 else gguf.quants.quantize(data, info.dtype)


def shard_headers(writer: gguf.GGUFWriter) -> list[bytes]:
    # Use the same headers, metadata, tensor order and alignment as stock GGUF.
    buffers = [io.BytesIO() for _ in writer.tensors]
    writer.fout = buffers
    writer.state = WriterState.EMPTY
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for buffer in buffers:
        writer.write_padding(buffer, buffer.tell())
    return [buffer.getvalue() for buffer in buffers]


def identity(path: Path) -> dict[str, int]:
    stat = path.stat()
    return {"size": stat.st_size, "device": stat.st_dev, "inode": stat.st_ino, "mtime_ns": stat.st_mtime_ns}


def sync_directory(path: Path) -> None:
    if os.name != "nt":
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def save_receipt(path: Path, state: dict) -> None:
    temp = path.with_suffix(".next")
    with temp.open("w", encoding="utf-8") as out:
        json.dump(state, out, indent=2, sort_keys=True)
        out.flush()
        os.fsync(out.fileno())
    os.replace(temp, path)
    sync_directory(path.parent)


@contextmanager
def conversion_lock(path: Path):
    with path.open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"could not lock conversion state at {path}") from error
        yield


def valid_shard(path: Path, record: dict, verify: bool) -> bool:
    if path.is_symlink() or not path.is_file():
        return False
    current = identity(path)
    if not verify:
        return current == record["file"]
    if current["size"] != record["file"]["size"]:
        return False
    digest = sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(8 * 2**20), b""):
            digest.update(data)
    return digest.hexdigest() == record["sha256"]


def publish(temp: Path, output: Path) -> None:
    # A hard link publishes on the same volume without replacing an existing file.
    os.link(temp, output)
    sync_directory(output.parent)
    temp.unlink()
    sync_directory(temp.parent)


def required_space(output: Path, size: int, reserve: int) -> None:
    free = shutil.disk_usage(output.parent).free
    if size and free < size + reserve:
        raise OSError(f"{free:,} bytes free in {output.parent}, {size:,} needed with {reserve:,} bytes reserved")


def write_shard(temp: Path, header: bytes, tensors: dict[str, TensorInfo],
                model: StreamingErgo, expected: int, reserve: int) -> dict:
    writer = model.gguf_writer
    digest = sha256()
    with temp.open("xb") as stream:
        def emit(data) -> None:
            if stream.write(data) != len(data):
                raise OSError(f"short write to {temp}")
            digest.update(data)

        emit(header)
        for name, info in tensors.items():
            padded = writer.ggml_pad(info.nbytes, writer.data_alignment)
            required_space(temp, padded, reserve)
            offset = stream.tell()
            for data in model.payload(name, info):
                emit(memoryview(np.ascontiguousarray(data)).cast("B"))
                del data
            if stream.tell() - offset != info.nbytes:
                raise ValueError(f"wrong payload size for {name}")
            emit(bytes(padded - info.nbytes))
            # Evaluated native lazy tensors cache their arrays. Release the graph
            # here so small tensors cannot accumulate across the conversion.
            info.tensor = None
        if stream.tell() != expected:
            raise ValueError(f"wrong shard size for {temp}")
        stream.flush()
        os.fsync(stream.fileno())
    return {"file": identity(temp), "sha256": digest.hexdigest()}


def convert(args: argparse.Namespace) -> None:
    source = args.snapshot.resolve(strict=True)
    output = args.outfile.parent.resolve() / args.outfile.name
    if sys.byteorder != "little" or output.suffix.lower() != ".gguf":
        raise ValueError("use a .gguf output on a little-endian system")
    torch.set_num_threads(args.threads)
    model = StreamingErgo(source, output, args.split_max_size, args.tile_bytes)
    model.prepare_tensors()
    model.prepare_metadata(vocab_only=False)
    writer = model.gguf_writer
    headers = shard_headers(writer)
    files = writer.format_shard_names(output)
    sizes = [len(header) + sum(writer.ggml_pad(t.nbytes, writer.data_alignment) for t in tensors.values())
             for header, tensors in zip(headers, writer.tensors)]
    engine = Path(__file__).resolve().parent
    recipe = sha256()
    for path in [Path(__file__), engine / "convert_hf_to_gguf.py", *sorted((engine / "gguf-py/gguf").glob("*.py"))]:
        recipe.update(path.read_bytes())
    plan = {
        "source": str(source),
        "input_files": {str(path.relative_to(source)): info for path, info in model.input_files.items()},
        "recipe_sha256": recipe.hexdigest(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "threads": args.threads,
        "tile_bytes": args.tile_bytes,
        "shards": {path.name: size for path, size in zip(files, sizes)},
        "shard_headers_sha256": {path.name: sha256(header).hexdigest()
                                 for path, header in zip(files, headers)},
        "output_total_bytes": sum(sizes),
        "output_types": dict(Counter(t.dtype.name for tensors in writer.tensors for t in tensors.values())),
    }
    if args.plan:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return

    output.parent.mkdir(parents=True, exist_ok=True)
    directory = output.with_name(f".{output.name}.streaming")
    directory.mkdir(exist_ok=True)
    receipt = directory / "progress.json"
    with conversion_lock(directory / "lock"):
        state = json.loads(receipt.read_bytes()) if receipt.exists() else {"plan": plan, "shards": {}}
        if state["plan"] != plan:
            raise ValueError(f"conversion inputs or recipe changed since {receipt}")
        pending = []
        for index, path in enumerate(files):
            temp = directory / f"{path.name}.partial"
            record = state["shards"].get(path.name)
            if path.exists() or path.is_symlink():
                if record is None or not valid_shard(path, record, args.verify_existing_sha):
                    raise FileExistsError(f"existing shard differs from the conversion receipt: {path}")
                if temp.exists() and path.samefile(temp):
                    temp.unlink()
            elif record is not None and valid_shard(temp, record, args.verify_existing_sha):
                publish(temp, path)
            else:
                temp.unlink(missing_ok=True)
                state["shards"].pop(path.name, None)
                pending.append((index, path, temp))
        required_space(output, sum(sizes[index] for index, _, _ in pending), args.reserve_bytes)
        for index, path, temp in pending:
            record = write_shard(temp, headers[index], writer.tensors[index], model, sizes[index], args.reserve_bytes)
            if any(identity(p) != info for p, info in model.input_files.items()):
                raise ValueError("source files changed during conversion")
            state["shards"][path.name] = record
            save_receipt(receipt, state)
            publish(temp, path)
            LOG.info("published %s (%d/%d)", path.name, len(state["shards"]), len(files))
        print(json.dumps({"first_shard": str(files[0]), "shards": len(files),
                          "total_bytes": sum(sizes), "receipt": str(receipt)}))


def size(value: str) -> int:
    multiplier = {"K": 10**3, "M": 10**6, "G": 10**9}.get(value[-1:].upper())
    return int(value[:-1]) * multiplier if multiplier is not None else int(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--outfile", type=Path, required=True)
    parser.add_argument("--split-max-size", type=size, default=16 * 10**9)
    parser.add_argument("--tile-bytes", type=size, default=32 * 2**20)
    parser.add_argument("--reserve-bytes", type=size, default=16 * 2**30)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--plan", action="store_true", help="print the conversion layout without writing GGUF files")
    parser.add_argument("--verify-existing-sha", action="store_true", help="rehash completed shards before resuming")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    if min(args.split_max_size, args.tile_bytes, args.threads) < 1 or args.reserve_bytes < 0:
        parser.error("sizes and thread count must be positive, and reserved bytes must be nonnegative")
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s: %(message)s")
    LOG.setLevel(logging.INFO)
    convert(args)


if __name__ == "__main__":
    main()
