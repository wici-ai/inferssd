# SPDX-License-Identifier: Apache-2.0
"""Expand GGML Q4_0 weights on the GPU immediately before the BF16 expert kernel."""
import triton
import triton.language as tl


@triton.jit
def _decode(src, dst, n, TILE: tl.constexpr):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    block = (i // 32) * 18
    # Each block stores one little-endian fp16 scale and two groups of 16 nibbles.
    bits = tl.load(src + block, i < n, 0).to(tl.uint16)
    bits |= tl.load(src + block + 1, i < n, 0).to(tl.uint16) << 8
    scale = bits.to(tl.float16, bitcast=True).to(tl.float32)
    packed = tl.load(src + block + 2 + i % 16, i < n, 0)
    q = (packed >> ((i % 32 // 16) * 4)) & 15
    tl.store(dst + i, (q.to(tl.int32) - 8) * scale, i < n)


def decode(src, dst):
    n = dst.numel()
    _decode[(triton.cdiv(n, 512),)](src, dst, n, TILE=512)
