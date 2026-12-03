#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Convert a local MXFP4 Ergo snapshot to GGUF using bounded tensor reads."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
import io
import json
import logging
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

from convert_hf_to_gguf import ErgoModel, ModelBase, ModelType, file_identity, get_model_architecture, gguf
from gguf.gguf_writer import TensorInfo, WriterState

LOG = logging.getLogger("ergo-streaming")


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
    current = file_identity(path)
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


class ShardDigest:
    def __init__(self, stream):
        self.stream = stream
        self.digest = sha256()

    def write(self, data) -> int:
        size = self.stream.write(data)
        if size != len(data):
            raise OSError(f"short write to {self.stream.name}")
        self.digest.update(data)
        return size


def write_shard(temp: Path, header: bytes, tensors: dict[str, TensorInfo],
                writer: gguf.GGUFWriter, expected: int, reserve: int) -> dict:
    with temp.open("xb") as stream:
        output = ShardDigest(stream)
        output.write(header)
        for info in tensors.values():
            required_space(temp, writer.ggml_pad(info.nbytes, writer.data_alignment), reserve)
            writer.write_tensor_payload(output, info, buffered=True)
        if stream.tell() != expected:
            raise ValueError(f"wrong shard size for {temp}")
        stream.flush()
        os.fsync(stream.fileno())
    return {"file": file_identity(temp), "sha256": output.digest.hexdigest()}


def convert(args: argparse.Namespace) -> None:
    source = args.snapshot.resolve(strict=True)
    output = args.outfile.parent.resolve() / args.outfile.name
    if sys.byteorder != "little" or output.suffix.lower() != ".gguf":
        raise ValueError("use a .gguf output on a little-endian system")
    torch.set_num_threads(args.threads)
    hparams = ModelBase.load_hparams(source, False)
    architecture = get_model_architecture(hparams, ModelType.TEXT)
    model_class = ModelBase.from_model_architecture(architecture, ModelType.TEXT)
    if (model_class is not ErgoModel
            or (hparams.get("quantization_config") or {}).get("quant_method") != "mxfp4"
            or not ModelBase.get_model_part_names(source, "model", ".safetensors")):
        raise ValueError("expected a local Ergo MXFP4 Safetensors snapshot")
    model = model_class(source, gguf.LlamaFileType.MOSTLY_BF16, output, hparams=hparams,
                        split_max_size=args.split_max_size, tensor_tile_bytes=args.tile_bytes)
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
            record = write_shard(temp, headers[index], writer.tensors[index], writer, sizes[index], args.reserve_bytes)
            if any(file_identity(p) != info for p, info in model.input_files.items()):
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
    parser.add_argument("--tile-bytes", type=size, default=ErgoModel.DEFAULT_TENSOR_TILE_BYTES)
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
