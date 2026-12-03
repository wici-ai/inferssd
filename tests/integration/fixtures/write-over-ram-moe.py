#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Expand cached Stories GGUF tensors for a physical out-of-core test."""

import argparse
import ctypes
import io
import json
import math
import os
import re
import shutil
import struct
import sys
from collections import namedtuple
from pathlib import Path

Tensor = namedtuple("Tensor", "name dims kind offset")
SCALAR_FORMATS = {
    0: "B",
    1: "b",
    2: "H",
    3: "h",
    4: "I",
    5: "i",
    6: "f",
    7: "?",
    10: "Q",
    11: "q",
    12: "d",
}
GIB = 1024**3
Q8_BLOCK_BYTES = 34
Q8_BLOCK_ELEMENTS = 32
EXPERT_WEIGHTS = (b".ffn_gate_exps.", b".ffn_up_exps.", b".ffn_down_exps.")
ROUTER = b".ffn_gate_inp."


def read_number(stream, code):
    return struct.unpack("<" + code, stream.read(struct.calcsize(code)))[0]


def read_string(stream):
    size = read_number(stream, "Q")
    return stream.read(size)


def skip_value(stream, kind):
    if kind == 8:
        stream.seek(read_number(stream, "Q"), os.SEEK_CUR)
    elif kind == 9:
        subkind = read_number(stream, "I")
        count = read_number(stream, "Q")
        if subkind in SCALAR_FORMATS:
            stream.seek(count * struct.calcsize(SCALAR_FORMATS[subkind]), os.SEEK_CUR)
        else:
            for _ in range(count):
                skip_value(stream, subkind)
    else:
        stream.seek(struct.calcsize(SCALAR_FORMATS[kind]), os.SEEK_CUR)


def aligned(size, align):
    return (size + align - 1) // align * align


def read_header(stream):
    if stream.read(4) != b"GGUF" or read_number(stream, "I") != 3:
        raise ValueError("expected a little-endian GGUF v3")
    tensor_count = read_number(stream, "Q")
    kv_count = read_number(stream, "Q")
    kv = {}
    for _ in range(kv_count):
        key = read_string(stream)
        start = stream.tell()
        skip_value(stream, read_number(stream, "I"))
        end = stream.tell()
        stream.seek(start)
        kv[key] = stream.read(end - start)

    tensors = []
    for _ in range(tensor_count):
        name = read_string(stream)
        dims = tuple(read_number(stream, "Q") for _ in range(read_number(stream, "I")))
        kind = read_number(stream, "I")
        offset = read_number(stream, "Q")
        tensors.append(Tensor(name, dims, kind, offset))
    alignment = struct.unpack(
        "<II", kv.get(b"general.alignment", struct.pack("<II", 4, 32))
    )[1]
    return kv, tensors, alignment, aligned(stream.tell(), alignment)


def as_string(data):
    return struct.pack("<Q", len(data)) + data


def write_header(stream, kv, tensors, alignment):
    stream.write(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kv)))
    for key, value in kv.items():
        stream.write(as_string(key))
        stream.write(value)
    for t in tensors:
        stream.write(as_string(t.name))
        stream.write(struct.pack("<I", len(t.dims)))
        stream.write(struct.pack("<" + "Q" * len(t.dims), *t.dims))
        stream.write(struct.pack("<IQ", t.kind, t.offset))
    padding = aligned(stream.tell(), alignment) - stream.tell()
    stream.write(bytes(padding))
    return stream.tell()


def tensor_size(tensor):
    if tensor.kind == 0:
        return math.prod(tensor.dims) * 4
    if tensor.kind == 8 and tensor.dims[0] % Q8_BLOCK_ELEMENTS == 0:
        return math.prod(tensor.dims) // Q8_BLOCK_ELEMENTS * Q8_BLOCK_BYTES
    raise ValueError(f"unexpected type or dimensions for {tensor.name!r}")


def allocated_bytes(path):
    if sys.platform != "win32":
        return path.stat().st_blocks * 512
    dll = ctypes.WinDLL("kernel32", use_last_error=True)
    query = dll.GetCompressedFileSizeW
    query.argtypes = [ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_uint32)]
    query.restype = ctypes.c_uint32
    high = ctypes.c_uint32()
    low = query(str(path.resolve()), ctypes.byref(high))
    if low == 0xFFFFFFFF and ctypes.get_last_error():
        raise ctypes.WinError(ctypes.get_last_error())
    return high.value << 32 | low


def write_repeated(stream, cycle, count):
    copies = max(1, min(count, 16 * 1024**2 // len(cycle)))
    chunk = cycle * copies
    whole, remainder = divmod(count, copies)
    for _ in range(whole):
        stream.write(chunk)
    if remainder:
        stream.write(chunk[: remainder * len(cycle)])


def enlarged_dims(tensor, expert_count, width_factor):
    d = tensor.dims
    if any(name in tensor.name for name in EXPERT_WEIGHTS):
        if len(d) != 3 or d[2] != 4 or tensor.kind not in (0, 8):
            raise ValueError(
                f"expected four F32 or Q8_0 expert slabs in {tensor.name!r}"
            )
        if b".ffn_down_exps." in tensor.name:
            return d[0] * width_factor, d[1], expert_count
        return d[0], d[1] * width_factor, expert_count
    if ROUTER in tensor.name:
        if len(d) != 2 or d[1] != 4 or tensor.kind != 0:
            raise ValueError(f"expected a four-expert F32 router in {tensor.name!r}")
        return d[0], expert_count
    return d


def write_weight(output, original_tensor, original, expert_count, width_factor):
    if any(name in original_tensor.name for name in EXPERT_WEIGHTS):
        if b".ffn_down_exps." in original_tensor.name:
            # Preserve each learned expert by zeroing the new input columns of
            # its down-projection. The preceding matrices can repeat learned rows.
            row = len(original) // (4 * original_tensor.dims[1])
            padding = bytes(row * (width_factor - 1))
            cycle = b"".join(
                original[i : i + row] + padding for i in range(0, len(original), row)
            )
        else:
            expert_bytes = len(original) // 4
            cycle = b"".join(
                original[i : i + expert_bytes] * width_factor
                for i in range(0, len(original), expert_bytes)
            )
        write_repeated(output, cycle, expert_count // 4)
    elif ROUTER in original_tensor.name:
        write_repeated(output, original, expert_count // 4)
    else:
        output.write(original)


def plan_output(tensors, expert_count, width_factor, alignment):
    offset = 0
    after = []
    for old in tensors:
        dims = enlarged_dims(old, expert_count, width_factor)
        new = Tensor(old.name, dims, old.kind, offset)
        after.append(new)
        offset += aligned(tensor_size(new), alignment)
    return after, offset


def tiny_dense_seed(original, kv, before, alignment, original_data):
    """Create four equivalent routed experts from each dense F32 SwiGLU FFN."""
    dense_experts = {
        b".ffn_gate.weight": b".ffn_gate_exps.weight",
        b".ffn_up.weight": b".ffn_up_exps.weight",
        b".ffn_down.weight": b".ffn_down_exps.weight",
    }
    after, data = [], []
    offset = 0
    for tensor in before:
        original.seek(original_data + tensor.offset)
        values = original.read(tensor_size(tensor))
        if len(values) != tensor_size(tensor) or tensor.kind != 0:
            raise ValueError(
                f"expected complete F32 stories260K tensor {tensor.name!r}"
            )
        name, dims = tensor.name, tensor.dims
        expert_suffix = next(
            (suffix for suffix in dense_experts if name.endswith(suffix)), None
        )
        if expert_suffix is not None:
            prefix = name[: -len(expert_suffix)]
            name = prefix + dense_experts[expert_suffix]
            dims = (*dims, 4)
            values *= 4
            if expert_suffix == b".ffn_gate.weight":
                router = Tensor(prefix + b".ffn_gate_inp.weight", (64, 4), 0, offset)
                after.append(router)
                data.append(bytes(tensor_size(router)))
                offset += aligned(len(data[-1]), alignment)
        after.append(Tensor(name, dims, tensor.kind, offset))
        data.append(values)
        offset += aligned(len(values), alignment)

    output = io.BytesIO()
    metadata = kv | {
        b"llama.expert_count": struct.pack("<II", 4, 4),
        b"llama.expert_used_count": struct.pack("<II", 4, 1),
    }
    data_start = write_header(output, metadata, after, alignment)
    for values in data:
        output.write(values)
        output.write(bytes(aligned(len(values), alignment) - len(values)))
    return output, metadata, after, data_start


def write_gguf(
    destination,
    kv,
    alignment,
    before,
    after,
    original,
    original_data,
    expert_count,
    width_factor,
):
    with destination.open("xb") as output:
        if sys.platform == "darwin":
            import fcntl

            fcntl.fcntl(output.fileno(), 48, 1)  # F_NOCACHE
        data_start = write_header(output, kv, after, alignment)
        for old, new in zip(before, after):
            original.seek(original_data + old.offset)
            original_bytes = original.read(tensor_size(old))
            if len(original_bytes) != tensor_size(old):
                raise ValueError(f"truncated input tensor {old.name!r}")
            write_weight(output, old, original_bytes, expert_count, width_factor)
            current_bytes = output.tell() - data_start - new.offset
            if current_bytes != tensor_size(new):
                raise RuntimeError(f"bad generated tensor length for {old.name!r}")
            output.write(bytes(aligned(current_bytes, alignment) - current_bytes))
        output.flush()
        os.fsync(output.fileno())

    report = {
        "size_bytes": destination.stat().st_size,
        "weight_bytes": sum(tensor_size(tensor) for tensor in after),
        "allocated_bytes": allocated_bytes(destination),
        "fixture": str(destination),
    }
    if report["allocated_bytes"] < report["weight_bytes"]:
        raise RuntimeError(f"weights were not fully allocated on disk: {report}")
    return report


def expand(source, destination, expert_count, width_factor, second):
    if not 4 <= expert_count <= 1024 or expert_count % 4:
        raise ValueError("experts must be a multiple of 4 from 4 to 1024")
    if width_factor < 1:
        raise ValueError("width factor must be positive")
    with source.open("rb") as original:
        kv, before, alignment, original_data = read_header(original)

        def num(key):
            return struct.unpack("<II", kv[key])[1]

        if kv.get(b"general.architecture") != struct.pack("<I", 8) + as_string(
            b"llama"
        ):
            raise ValueError("expected a Stories GGUF with the Llama architecture")
        base_width = num(b"llama.feed_forward_length")
        if (
            base_width == 172
            and num(b"llama.embedding_length") == 64
            and b"llama.expert_count" not in kv
        ):
            original, kv, before, original_data = tiny_dense_seed(
                original, kv, before, alignment, original_data
            )
        elif base_width != 768 or num(b"llama.expert_count") != 4:
            raise ValueError(
                "expected stories260K F32 or the four-expert stories15M_MOE Q8_0"
            )
        kv[b"llama.expert_count"] = struct.pack("<II", 4, expert_count)
        kv[b"llama.expert_used_count"] = struct.pack("<II", 4, 1)
        kv[b"llama.feed_forward_length"] = struct.pack(
            "<II", 4, width_factor * base_width
        )

        files = [(destination, kv, before)]
        if second is not None:
            primary = re.fullmatch(
                r"(.+)-00001-of-00002\.gguf", destination.name, re.IGNORECASE
            )
            if (
                primary is None
                or second.name.lower() != f"{primary[1]}-00002-of-00002.gguf".lower()
            ):
                raise ValueError(
                    "use matching canonical -00001-of-00002.gguf and -00002-of-00002.gguf names"
                )
            experts = [
                t for t in before if any(name in t.name for name in EXPERT_WEIGHTS)
            ]
            if len(experts) not in (15, 18):
                raise ValueError("expected fifteen or eighteen expert weight tensors")
            secondary = set(experts[-(len(experts) * 3 // 10) :])
            split_metadata = {
                b"split.count": struct.pack("<IH", 2, 2),
                b"split.tensors.count": struct.pack("<Ii", 5, len(before)),
            }
            if b"general.alignment" in kv:
                split_metadata[b"general.alignment"] = kv[b"general.alignment"]
            files = [
                (
                    destination,
                    kv | split_metadata | {b"split.no": struct.pack("<IH", 2, 0)},
                    [t for t in before if t not in secondary],
                ),
                (
                    second,
                    split_metadata | {b"split.no": struct.pack("<IH", 2, 1)},
                    [t for t in before if t in secondary],
                ),
            ]

        plan = []
        demands = {}
        for path, metadata, old_tensors in files:
            if path.exists():
                raise FileExistsError(path)
            new_tensors, data_bytes = plan_output(
                old_tensors, expert_count, width_factor, alignment
            )
            device = path.parent.stat().st_dev
            required = demands.get(device, 0) + data_bytes + 64 * 1024**2
            if shutil.disk_usage(path.parent).free < required:
                raise RuntimeError(
                    f"need at least {required / GIB:.2f} GiB free at {path.parent}"
                )
            demands[device] = required
            plan.append((path, metadata, old_tensors, new_tensors, data_bytes))

        results = []
        for path, metadata, old_tensors, new_tensors, data_bytes in plan:
            print(
                f"Writing {data_bytes / GIB:.2f} GiB of GGUF tensor data to {path}",
                flush=True,
            )
            results.append(
                write_gguf(
                    path,
                    metadata,
                    alignment,
                    old_tensors,
                    new_tensors,
                    original,
                    original_data,
                    expert_count,
                    width_factor,
                )
            )

    receipt = {
        "experts": expert_count,
        "selected_experts": 1,
        "expanded_ffn_width": width_factor * base_width,
        "size_bytes": sum(row["size_bytes"] for row in results),
        "weight_bytes": sum(row["weight_bytes"] for row in results),
        "allocated_bytes": sum(row["allocated_bytes"] for row in results),
        "files": results,
    }
    print(json.dumps(receipt, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="stories260K.gguf or stories15M_MOE-Q8_0.gguf"
    )
    parser.add_argument("destination", type=Path)
    parser.add_argument("--experts", type=int, default=1024)
    parser.add_argument("--width-factor", type=int, default=8)
    parser.add_argument(
        "--second",
        type=Path,
        help="write the second canonical shard to a separate path",
    )
    args = parser.parse_args()
    expand(args.source, args.destination, args.experts, args.width_factor, args.second)


if __name__ == "__main__":
    main()
