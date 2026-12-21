"""PyTorch BF16 DiT blocks shared by every offload strategy.

Adapted from ssdiffuse (https://github.com/samuelyeung03/ssdiffuse),
Copyright 2026 Samuel Man Hin Yeung, licensed under Apache-2.0.
Modified for InferSSD integration (package import paths and Python 3.9+ typing).
"""

from __future__ import annotations

from typing import Tuple

import torch
from torch import nn
from torch.nn import functional as F

from scripts.bench.diffusion.workload import Geometry


class Attention(nn.Module):
    def __init__(self, g: Geometry, device: str) -> None:
        super().__init__()
        self.g = g
        options = {"dtype": torch.bfloat16, "device": device}
        self.qkv_proj = nn.Linear(g.hidden, 3 * g.heads * g.head_dim, bias=False, **options)
        self.out_proj = nn.Linear(g.heads * g.head_dim, g.hidden, bias=False, **options)
        self.q_norm = nn.RMSNorm(g.head_dim, eps=1e-6, **options)
        self.k_norm = nn.RMSNorm(g.head_dim, eps=1e-6, **options)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        g = self.g
        # The original checkpoint orders projection rows as per-head [Q,K,V].
        q, k, v = self.qkv_proj(x).view(-1, g.heads, 3, g.head_dim).unbind(2)
        q = rotate(self.q_norm(q), cos, sin)
        k = rotate(self.k_norm(k), cos, sin)
        attended = []
        for a, b in zip(g.cu_seqlens, g.cu_seqlens[1:]):
            attended.append(
                F.scaled_dot_product_attention(
                    q[a:b].transpose(0, 1).unsqueeze(0),
                    k[a:b].transpose(0, 1).unsqueeze(0),
                    v[a:b].transpose(0, 1).unsqueeze(0),
                )
                .squeeze(0)
                .transpose(0, 1)
                .reshape(b - a, -1)
            )
        return self.out_proj(torch.cat(attended))


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat((first * cos - second * sin, second * cos + first * sin), dim=-1)


class SwiGLU(nn.Module):
    def __init__(self, g: Geometry, device: str) -> None:
        super().__init__()
        options = {"dtype": torch.bfloat16, "device": device}
        self.fc1 = nn.Linear(g.hidden, 2 * g.ffn, bias=False, **options)
        self.fc2 = nn.Linear(g.ffn, g.hidden, bias=False, **options)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.fc1(x).chunk(2, dim=-1)
        return self.fc2(F.silu(gate) * up)


class AdaLN(nn.Module):
    def __init__(self, g: Geometry, device: str) -> None:
        super().__init__()
        self.hidden = g.hidden
        self.linear = nn.Linear(
            g.condition_dim, 18 * g.hidden, dtype=torch.bfloat16, device=device
        )

    def forward(self, condition: torch.Tensor) -> torch.Tensor:
        return self.linear(condition).view(-1, 6, self.hidden)


class Block(nn.Module):
    def __init__(self, g: Geometry, device: str) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(g.hidden, eps=1e-6, dtype=torch.bfloat16, device=device)
        self.norm2 = nn.RMSNorm(g.hidden, eps=1e-6, dtype=torch.bfloat16, device=device)
        self.attn = Attention(g, device)
        self.mlp = SwiGLU(g, device)
        self.adaln_proj = AdaLN(g, device)

    def forward(
        self,
        x: torch.Tensor,
        condition: torch.Tensor,
        indices: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = self.adaln_proj(condition).unbind(1)
        h = self.norm1(x) * (1 + scale_a[indices]) + shift_a[indices]
        x = x + gate_a[indices] * self.attn(h, cos, sin)
        h = self.norm2(x) * (1 + scale_m[indices]) + shift_m[indices]
        return x + gate_m[indices] * self.mlp(h)


class Stack(nn.Module):
    def __init__(self, g: Geometry, device: str = "meta") -> None:
        super().__init__()
        self.blocks = nn.ModuleList(Block(g, device) for _ in range(g.blocks))
        self.requires_grad_(False)

    def forward(self, x: torch.Tensor, *support: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x, *support)
        return x


def inputs(g: Geometry, device: str, seed: int) -> Tuple[torch.Tensor, ...]:
    generator = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(
        (g.cu_seqlens[-1], g.hidden), dtype=torch.bfloat16, device=device, generator=generator
    )
    condition = F.silu(
        torch.randn(
            (g.conditions, g.condition_dim),
            dtype=torch.bfloat16,
            device=device,
            generator=generator,
        )
    )
    row = torch.arange(g.cu_seqlens[-1], device=device)
    indices = row % (g.conditions * 3)
    half_dim = g.head_dim // 2
    freq = 10000 ** (-torch.arange(half_dim, dtype=torch.float32, device=device) / half_dim)
    phase = (row[:, None] * freq)[..., None, :]
    return x, condition, indices, phase.cos().to(x.dtype), phase.sin().to(x.dtype)
