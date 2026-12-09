# SPDX-License-Identifier: Apache-2.0
"""Create a separate MAGI-2 preview safetensors directory with GGML Q4_0 experts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import shutil
import struct
from tempfile import TemporaryDirectory

from gguf import GGMLQuantizationType, quantize
import numpy as np
from safetensors import safe_open
import torch


SUFFIXES = tuple(".moe_mlp." + role for role in ("W_gate", "W_up", "W_down"))


def write_shard(source, destination):
    with source.open('rb') as original, safe_open(source, framework='pt') as tensors:
        length, = struct.unpack('<Q', original.read(8))
        header = json.loads(original.read(length))
        metadata = header.pop('__metadata__', {})
        keys = sorted(tensors.keys(), key=lambda k: header[k]['data_offsets'][0])
        result = {}
        cursor = 0
        experts = {k for k in keys if k.endswith(SUFFIXES)}
        for key in keys:
            item = header[key]
            a, b = item['data_offsets']
            shape = item['shape']
            size = b - a
            dtype = item['dtype']
            if key in experts:
                if dtype != 'BF16' or len(shape) != 3 or shape[-1] % 32:
                    raise ValueError(f"{key}: expected BF16 expert matrices with 32-column blocks")
                shape = [*shape[:-1], shape[-1] // 32 * 18]
                size, dtype = math.prod(shape), 'U8'
            result[key] = dict(dtype=dtype, shape=shape, data_offsets=[cursor, cursor+size])
            cursor += size
        if experts:
            metadata['inferssd_expert_quantization'] = 'Q4_0'
        result['__metadata__'] = metadata
        encoded = json.dumps(result, separators=(',', ':')).encode()
        encoded += b' ' * (-(8 + len(encoded)) % 4096)
        with destination.open('xb') as target:
            target.write(struct.pack('<Q', len(encoded)))
            target.write(encoded)
            for key in keys:
                if key in experts:
                    view = tensors.get_slice(key)
                    for start in range(0, view.get_shape()[0], 4):
                        data = view[start:start+4].float().numpy()
                        if not np.isfinite(data).all():
                            raise ValueError(f"{key}: non-finite expert weights")
                        packed = quantize(data, GGMLQuantizationType.Q4_0)
                        scales = packed.reshape(-1,18)[:, :2].copy().view(np.float16)
                        if not np.isfinite(scales).all():
                            raise ValueError(f"{key}: Q4_0 scale overflow")
                        target.write(memoryview(np.ascontiguousarray(packed)).cast('B'))
                else:
                    a, b = header[key]['data_offsets']
                    original.seek(8 + length + a)
                    left = b - a
                    while left:
                        chunk = original.read(min(8 << 20, left))
                        if not chunk:
                            raise EOFError(key)
                        target.write(chunk)
                        left -= len(chunk)
            if target.tell() != 8 + len(encoded) + cursor:
                raise ValueError(f"{source}: packed payload size mismatch")
        return len(experts), cursor


def convert(source, output, workers=1):
    source, output = source.resolve(strict=True), output.absolute()
    if workers < 1:
        raise ValueError("worker count must be positive")
    if output.exists() or source in output.resolve().parents:
        raise ValueError("use a new output directory outside the input checkpoint")
    output.parent.mkdir(parents=True, exist_ok=True)
    index_name = "model.safetensors.index.json"
    index_path = source / index_name
    index = json.loads(index_path.read_text()) if index_path.exists() else None
    files = set(index['weight_map'].values()) if index else {'model.safetensors'}
    if any(Path(f).name != f for f in files):
        raise ValueError("expected shard filenames relative to the checkpoint directory")
    count = total = 0
    # Publish only after all payloads and the index have been written.
    with TemporaryDirectory(dir=output.parent, prefix='.magi2-q4-') as temp:
        stage = Path(temp) / 'preview'
        stage.mkdir()
        def convert_one(name):
            return write_shard(source / name, stage / name)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for name, (n, size) in zip(sorted(files), pool.map(convert_one, sorted(files))):
                count += n
                total += size
                print(f"{name}: {n} routed matrices, {size} payload bytes", flush=True)
        if not count:
            raise ValueError("checkpoint contains no MAGI-2 routed expert matrices")
        for f in source.iterdir():
            if f.is_file() and f.name != index_name and f.suffix not in ('.safetensors', '.bin', '.pt', '.pth'):
                shutil.copyfile(f, stage / f.name)
        if index:
            index.setdefault('metadata', {})['total_size'] = total
            (stage / index_name).write_text(json.dumps(index, indent=2) + '\n')
        os.rename(stage, output)
    print(f"{count} Q4_0 expert matrices; {total} total payload bytes", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=1, help="independent shard conversion threads")
    args = parser.parse_args()
    torch.set_num_threads(1)
    convert(args.source, args.output, args.workers)
