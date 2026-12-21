"""Common DiT block geometry, checkpoint admission, and synthetic checkpoints.

Adapted from ssdiffuse (https://github.com/samuelyeung03/ssdiffuse),
Copyright 2026 Samuel Man Hin Yeung, licensed under Apache-2.0.
Modified for InferSSD integration (Python 3.9+ compatibility, MEDIUM benchmark
geometry, and deterministic synthetic BF16 safetensors checkpoint generation).
"""

from __future__ import annotations

import json
import struct
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from math import prod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from inferssd.diffusion import TensorSpec, parse_safetensors


@dataclass(frozen=True)
class Geometry:
    blocks: int
    hidden: int
    heads: int
    head_dim: int
    ffn: int
    condition_dim: int
    cu_seqlens: Tuple[int, ...]
    conditions: int = 5

    @property
    def shapes(self) -> Dict[str, Tuple[int, ...]]:
        h, a, f = self.hidden, self.heads * self.head_dim, self.ffn
        return {
            "adaln_proj.linear.bias": (18 * h,),
            "adaln_proj.linear.weight": (18 * h, self.condition_dim),
            "attn.k_norm.weight": (self.head_dim,),
            "attn.out_proj.weight": (h, a),
            "attn.q_norm.weight": (self.head_dim,),
            "attn.qkv_proj.weight": (3 * a, h),
            "mlp.fc1.weight": (2 * f, h),
            "mlp.fc2.weight": (h, f),
            "norm1.weight": (h,),
            "norm2.weight": (h,),
        }

    @property
    def block_bytes(self) -> int:
        return sum(2 * prod(shape) for shape in self.shapes.values())

    def with_blocks(self, blocks: int) -> Geometry:
        if blocks < 1:
            raise ValueError("blocks must be at least 1")
        return replace(self, blocks=blocks)

    def describe(self) -> Dict[str, Any]:
        return {
            **asdict(self),
            "dtype": "BF16",
            "tokens": self.cu_seqlens[-1],
            "attention_width": self.heads * self.head_dim,
            "adaln_width": 18 * self.hidden,
            "bytes_per_block": self.block_bytes,
            "block_stack_bytes": self.blocks * self.block_bytes,
        }


H3 = Geometry(50, 5376, 56, 128, 14336, 2688, (0, 32620, 32640))
MEDIUM = Geometry(12, 2048, 16, 128, 5632, 1024, (0, 4080, 4096))
TINY = Geometry(2, 16, 2, 8, 32, 8, (0, 8, 12))
GEOMETRIES: Dict[str, Geometry] = {"tiny": TINY, "medium": MEDIUM, "h3": H3}

H3_CHECKPOINT_BYTES = 66_280_430_144
H3_INDEX_SHA256 = "fb457a26ffa6294660e249b0ddd03a337f2e5393f770b5c34c8b8f90a29a7efb"

# BF16 bit patterns (little-endian uint16): 1.0 = 0x3F80, 0.0 = 0x0000, ~0.0078125 = 0x3C00.
_BF16_ONE = struct.pack("<H", 0x3F80)
_BF16_ZERO = struct.pack("<H", 0x0000)
_BF16_SMALL_VALS = (
    struct.pack("<H", 0x3C00),  # +0.0078125
    struct.pack("<H", 0xBC00),  # -0.0078125
    struct.pack("<H", 0x3B80),  # +0.00390625
    struct.pack("<H", 0xBB80),  # -0.00390625
)


@dataclass(frozen=True)
class TensorSlice:
    name: str
    key: str
    shard: Path
    shape: Tuple[int, ...]
    offset: int
    nbytes: int
    spec: Optional[TensorSpec] = None


def write_synthetic_checkpoint(
    directory: Path,
    geometry: Geometry,
    *,
    seed: int = 0,
    shards: int = 1,
) -> Checkpoint:
    """Create a deterministic, numerically finite BF16 safetensors checkpoint on disk."""
    if shards < 1:
        raise ValueError("shards must be at least 1")
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    shard_count = min(shards, geometry.blocks)
    blocks_per_shard = (geometry.blocks + shard_count - 1) // shard_count
    weight_map: Dict[str, str] = {}

    for shard_idx in range(shard_count):
        start_block = shard_idx * blocks_per_shard
        end_block = min(geometry.blocks, start_block + blocks_per_shard)
        shard_name = f"model-{shard_idx + 1:05d}-of-{shard_count:05d}.safetensors"
        header: Dict[str, Any] = {}
        entries: List[Tuple[str, str, int, Tuple[int, ...], int]] = []
        offset = 0
        for block_idx in range(start_block, end_block):
            for name, shape in geometry.shapes.items():
                key = f"blocks.{block_idx}.{name}"
                size = 2 * prod(shape)
                header[key] = {
                    "dtype": "BF16",
                    "shape": list(shape),
                    "data_offsets": [offset, offset + size],
                }
                weight_map[key] = shard_name
                entries.append((key, name, block_idx, shape, size))
                offset += size
        raw_header = json.dumps(header, separators=(",", ":")).encode("utf-8")
        shard_path = directory / shard_name
        chunk_bytes = 1 << 20
        with shard_path.open("wb") as handle:
            handle.write(struct.pack("<Q", len(raw_header)))
            handle.write(raw_header)
            for _key, name, block_idx, _shape, size in entries:
                if name.endswith("norm1.weight") or name.endswith("norm2.weight") or "norm." in name:
                    pattern = _BF16_ONE * 4096
                elif name.endswith(".bias"):
                    pattern = _BF16_ZERO * 4096
                else:
                    # Deterministic small alternating BF16 values that keep multi-block forward finite.
                    rot = (seed + block_idx + len(name)) % len(_BF16_SMALL_VALS)
                    unit = b"".join(
                        _BF16_SMALL_VALS[(rot + i) % len(_BF16_SMALL_VALS)] for i in range(4)
                    )
                    pattern = unit * 1024
                block_buf = pattern * max(1, chunk_bytes // len(pattern))
                remaining = size
                while remaining > 0:
                    take = min(remaining, len(block_buf))
                    handle.write(block_buf[:take])
                    remaining -= take

    index_path = directory / "model.safetensors.index.json"
    index_path.write_text(json.dumps({"weight_map": weight_map}, indent=2, sort_keys=True) + "\n")
    return Checkpoint(directory, geometry, require_original=False)


class Checkpoint:
    """Locate original grouped-QKV BF16 tensors without touching their payloads."""

    def __init__(
        self,
        directory: Path,
        geometry: Geometry,
        *,
        require_original: bool = False,
    ) -> None:
        self.directory = directory.resolve()
        index = self.directory / "model.safetensors.index.json"
        raw_index = index.read_bytes()
        self.index_sha256 = sha256(raw_index).hexdigest()
        if require_original and self.index_sha256 != H3_INDEX_SHA256:
            raise ValueError(f"checkpoint index differs from the archived FL2VA original: {index}")
        weight_map = json.loads(raw_index)["weight_map"]
        shards = sorted(set(weight_map.values()))
        self.shards = [self.directory / shard for shard in shards]
        self.identities: Dict[str, Dict[str, Any]] = {}
        shard_specs: Dict[Path, Dict[str, TensorSpec]] = {}
        total = 0
        for shard in self.shards:
            if shard.parent != self.directory or shard.suffix != ".safetensors":
                raise ValueError(f"invalid checkpoint shard path: {shard}")
            # Delegate header validation, non-overlapping extent checks, and file-identity
            # capture ((st_dev, st_ino)) to the shared inferssd.diffusion parser.
            specs = parse_safetensors(shard)
            with shard.open("rb") as handle:
                stat = shard.stat()
                (size,) = struct.unpack("<Q", handle.read(8))
                raw_header = handle.read(size)
            shard_specs[shard] = specs
            total += stat.st_size - 8 - size
            self.identities[shard.name] = {
                "size_bytes": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "header_sha256": sha256(raw_header).hexdigest(),
            }
        self.payload_bytes = total
        if require_original and total != H3_CHECKPOINT_BYTES:
            raise ValueError(f"checkpoint payload bytes differ: {total}")
        self.blocks: List[List[TensorSlice]] = []
        expected = {
            f"blocks.{block}.{name}" for block in range(geometry.blocks) for name in geometry.shapes
        }
        if {key for key in weight_map if key.startswith("blocks.")} != expected:
            raise ValueError("checkpoint block inventory differs from the requested geometry")
        for block in range(geometry.blocks):
            slices: List[TensorSlice] = []
            for name, shape in geometry.shapes.items():
                key = f"blocks.{block}.{name}"
                shard = self.directory / weight_map[key]
                spec = shard_specs[shard].get(key)
                size = 2 * prod(shape)
                if (
                    spec is None
                    or spec.dtype != "BF16"
                    or spec.shape != shape
                    or spec.source.nbytes != size
                ):
                    raise ValueError(f"checkpoint tensor differs from expected BF16 range: {key}")
                slices.append(
                    TensorSlice(name, key, shard, shape, spec.source.offset, size, spec=spec)
                )
            self.blocks.append(slices)

    def describe(self) -> Dict[str, Any]:
        return {
            "directory": str(self.directory),
            "index_sha256": self.index_sha256,
            "shards": self.identities,
            "payload_bytes": self.payload_bytes,
            "shard_verification": "file sizes and header hashes",
        }
