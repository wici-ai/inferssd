# SPDX-License-Identifier: Apache-2.0
"""Four-forward CPU integration check with SandAI's block loop and real reader I/O."""

import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from inference.model.magi2_preview import ModalityDispatcher, TransformerBlock, VarlenHandler
from safetensors.torch import save_file

from _magi2_ssd import Reader
from inferssd_magi2 import ExpertBatch, Shard, sample_with_expert_cache


class ProbeLayer(torch.nn.Module):
    def __init__(self, index, reader, matrices):
        super().__init__()
        self.index = index
        if 2 <= index < 38:
            self.ssd_experts = ExpertBatch(reader, matrices, 0, 1, 1, 1, host_base=index - 2)

    def forward(self, hidden_states, rope, varlen_handler, modality_dispatcher, cp_split_sizes) -> torch.Tensor:
        if self.index < 2:
            return hidden_states * 2
        if self.index >= 38:
            return hidden_states
        weights = self.ssd_experts._weights([0], hidden_states.device)
        weight = weights[0][0, 0, 0]
        if self.index == 2:
            return hidden_states * (1 + weight)
        return hidden_states + weight


class ProbeSampler:
    def __init__(self, reader, matrices):
        self.reader = reader
        # Use the real packing/dispatch loop with inexpensive test layers.
        self.model = torch.nn.Module()
        block = TransformerBlock.__new__(TransformerBlock)
        torch.nn.Module.__init__(block)
        block.layers = torch.nn.ModuleList(ProbeLayer(i, reader, matrices) for i in range(40))
        self.model.block = block
        self.dispatch = ModalityDispatcher(torch.tensor([0, 1, 2, 0, 1, 2]), 3)
        bounds = torch.tensor([0, 3, 6], dtype=torch.int32)
        self.varlen = VarlenHandler(bounds, bounds, 3, 3)

    def sample(self, inputs):
        outputs, disk_rows = [], []
        packed = (torch.arange(48).reshape(6, 8) % 4 + 1).to(torch.bfloat16)
        for step in inputs.video_t_list:
            before = self.reader.stats["ssd_matrix_rows"]
            x = packed * inputs.scales[step]
            outputs.append(self.model.block(x, None, self.varlen, self.dispatch, None))
            disk_rows.append(self.reader.stats["ssd_matrix_rows"] - before)
            if step == inputs.fail_at:
                raise RuntimeError("test sampling interruption")
        return torch.stack(outputs), disk_rows


@torch.no_grad()
def check(path):
    size = 2 * 32 * 64
    save_file({role: torch.ones((1, 32, 64), dtype=torch.bfloat16) for role in ("gate", "up", "down")}, path)
    shard = Shard(path)
    matrices = [shard.matrix(role, (1, 32, 64)) for role in ("gate", "up", "down")]
    reader = Reader()
    reader.configure(36, [size] * 3, 0, 1)
    sampler = ProbeSampler(reader, matrices)
    original = sampler.model.block.forward
    inputs = SimpleNamespace(video_t_list=range(4), scales=[1, 1, 1, 1], fail_at=None)

    def run(threshold):
        with patch.dict(os.environ, INFERSSD_MAGI2_CACHE_DIT_THRESHOLD=threshold):
            return sample_with_expert_cache(sampler, inputs)

    exact, full = run("0")
    assert full == [108] * 4
    repeated, rows = run("0.01")
    print("repeated input, SSD matrix rows per forward:", rows)
    assert rows == [108, 0, 108, 0]
    torch.testing.assert_close(repeated, exact, rtol=0, atol=0)
    inputs.scales = [1, 2, 4, 8]
    exact, _ = run("0")
    changed, rows = run("0.01")
    print("changing input, SSD matrix rows per forward:", rows)
    assert rows == full
    torch.testing.assert_close(changed, exact, rtol=0, atol=0)
    inputs.scales = [4, 5, 8, 10]
    exact, _ = run("0")
    approximate, rows = run("0.5")
    errors = (approximate - exact).abs().flatten(1).amax(1).tolist()
    print("nearby inputs, SSD matrix rows and maximum absolute differences:", rows, errors)
    assert rows == [108, 0, 108, 0]
    assert all((error > 0) == (reads == 0) for error, reads in zip(errors, rows))
    inputs.fail_at = 1
    try:
        run("0.01")
    except RuntimeError as exc:
        assert str(exc) == "test sampling interruption", str(exc)
    else:
        raise AssertionError("sampling interruption lost")
    assert sampler.model.block.forward == original and not getattr(sampler.model.block, "_is_cached", False)
    inputs.fail_at = None
    final, rows = run("0")
    assert rows == full
    torch.testing.assert_close(final, exact, rtol=0, atol=0)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(tmp) / "probes.safetensors")
