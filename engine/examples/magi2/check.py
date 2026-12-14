# SPDX-License-Identifier: Apache-2.0
"""Compare SSD batches with SandAI's deterministic resident BF16 kernel on CUDA."""

import argparse
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from inference.flash_mh_moe import (
    compute_topk_probs_and_indices,
    flash_mh_moe_global_sort,
)
from inference.flash_mh_moe.triton.mh_moe_fwd import mh_moe_fwd_func
from inferssd_magi2 import ExpertBatch, Shard, bind_experts, sample_with_expert_cache
from inferssd_magi2 import _auto_cache_budget, _reader_from_env

ROLES = ("W_gate", "W_up", "W_down")


class Layer(torch.nn.Module):
    def __init__(self, shape, heads, local_heads):
        super().__init__()
        rows, dim, hidden = shape
        self.num_heads = heads
        self.local_num_heads = local_heads
        self.num_experts = rows // heads
        for role in ROLES:
            dims = (hidden, dim) if role == "W_down" else (dim, hidden)
            self.register_parameter(
                role,
                torch.nn.Parameter(
                    torch.empty(
                        local_heads * self.num_experts,
                        *dims,
                        dtype=torch.bfloat16,
                        device="meta",
                    )
                ),
            )


def compare(path, prefix, heads, local_heads, rank, tokens, batch, topk, stream_path=None,
            expect_host_hits=False):
    local_start = rank * local_heads
    keys = [prefix + "." + role for role in ROLES]
    with safe_open(path, framework="pt") as f:
        shape = f.get_slice(keys[0]).get_shape()
        dim = shape[1]
        model = torch.nn.Module()
        parent = model
        for part in prefix.split(".")[:-1]:
            child = torch.nn.Module()
            parent.add_module(part, child)
            parent = child
        layer = Layer(shape, heads, local_heads)
        parent.add_module(prefix.split(".")[-1], layer)
        experts = layer.num_experts
        first, last = (
            local_start * experts,
            min(shape[0], (local_start + local_heads) * experts),
        )

        def resident(key):
            t = f.get_tensor(key)[first:last].to("cuda")
            if t.shape[0] < local_heads * experts:
                t = torch.cat(
                    [t, t.new_zeros((local_heads * experts - t.shape[0], *t.shape[1:]))]
                )
            return t

        gate = resident(prefix + ".gate").reshape(local_heads, experts, dim)
        bias = resident(prefix + ".router.expert_bias_ema").reshape(
            local_heads, experts
        )
        x = torch.randn(tokens, local_heads, dim, dtype=torch.bfloat16, device="cuda")
        logits = torch.einsum("shd,hed->hse", x.float(), gate.float())
        probs, ids = compute_topk_probs_and_indices(logits, topk, "sigmoid", bias)
        probs *= 4.9
        gather, sorted_probs, offsets = flash_mh_moe_global_sort(probs, ids, experts)
        torch.cuda.reset_peak_memory_stats()
        expected = mh_moe_fwd_func(
            x,
            gather,
            sorted_probs,
            offsets,
            *(resident(k) for k in keys),
            deterministic=True,
        )
        torch.cuda.synchronize()
        ref_peak = torch.cuda.max_memory_allocated()
    bind_experts(model, dict.fromkeys(keys, stream_path or path), Layer, rank, batch)
    assert not model.state_dict()
    torch.cuda.reset_peak_memory_stats()
    got = layer.ssd_experts(x, probs, ids)
    torch.cuda.synchronize()
    streamed_peak = torch.cuda.max_memory_allocated()
    diff = (got.float() - expected.float()).abs()
    active = int(torch.count_nonzero(offsets.diff()[: max(0, last - first)]))
    print(
        f"tokens={tokens} heads={heads} local_heads={local_heads} rank={rank} batch={batch} "
        f"active_experts={active} topk={topk} differing={int(diff.count_nonzero())} max_abs={diff.max().item():g} "
        f"resident_peak={ref_peak} streamed_peak={streamed_peak}",
        flush=True,
    )
    torch.testing.assert_close(got, expected, rtol=0, atol=0)
    if expect_host_hits:
        stream = layer.ssd_experts
        before = stream.reader.stats
        assert before["host_resident_bytes"] > 0
        torch.testing.assert_close(stream(x, probs, ids), expected, rtol=0, atol=0)
        after = stream.reader.stats
        assert after["host_hits"] > before["host_hits"]
        assert after["ssd_payload_bytes"] == before["ssd_payload_bytes"]
    if layer.ssd_experts.pipeline is not None and local_heads == heads == 3:
        # Wrap the two slots, fill one resident head, then reuse that head.
        stream = layer.ssd_experts
        stream.cache_rows = experts
        stream.clear_cache()
        for hits in (0, experts):
            before = stream.hits
            torch.testing.assert_close(stream(x, probs, ids), expected, rtol=0, atol=0)
            assert stream.hits - before == hits
    if tokens <= 9 and dim == 256 and rank == 0:
        # Independent FP32 matrix products check the desktop-specific Triton tile.
        reference = torch.zeros_like(x, dtype=torch.float32)
        with safe_open(path, framework="pt") as f:
            views = [f.get_slice(key) for key in keys]
            for h in range(local_heads):
                for t in range(tokens):
                    for j, e in enumerate(ids[h, t].tolist()):
                        row = (h + local_start) * experts + e
                        wg, wu, wd = [
                            view[row : row + 1][0].to(x.device).float()
                            for view in views
                        ]
                        token = x[t, h].float()
                        gate_value = (token @ wg).clamp(max=7)
                        up_value = (token @ wu).clamp(-7, 7)
                        hidden = (
                            gate_value * (1.702 * gate_value).sigmoid() * (up_value + 1)
                        ).bfloat16()
                        contribution = (hidden.float() @ wd) * probs[h, t, j]
                        reference[t, h] += contribution.bfloat16().float()
        max_err = (got.float() - reference.bfloat16().float()).abs().max().item()
        print(f"independent SwiGLU7 reference: max_abs={max_err:.6g}", flush=True)
        torch.testing.assert_close(
            got.float(), reference.bfloat16().float(), rtol=0.02, atol=0.003
        )
    assert layer.ssd_experts(x[:0], probs[:, :0], ids[:, :0]).shape == (
        0,
        local_heads,
        dim,
    )


def check_row_cache(path):
    from _magi2_ssd import Reader

    class CountReader:
        def __init__(self):
            self.reader = Reader()
            self.rows_read = 0

        def rows(self, fd, offset, size, ids):
            self.rows_read += len(ids)
            return self.reader.rows(fd, offset, size, ids)

    reader = CountReader()
    shard = Shard(path)
    matrices = [shard.matrix("moe." + role, (15, 64, 64)) for role in ROLES]
    # Rank-local ids map to physical rows 5..9. The cache boundary lies
    # inside the batch, with different missing ids on successive forwards.
    stream = ExpertBatch(reader, matrices, 1, 3, 5, 4, cache_rows=3)
    device = torch.device("cuda", torch.cuda.current_device())
    with safe_open(path, framework="pt") as f:
        for ids, hits in [([0, 2, 4], 0), ([1, 2, 3, 4], 1), ([0, 1, 2], 3), ([0, 2], 2)]:
            reads_before, hits_before = reader.rows_read, stream.hits
            for role, weight in zip(ROLES, stream._weights(ids, device)):
                expected = f.get_tensor("moe." + role)[[5 + i for i in ids]]
                torch.testing.assert_close(weight.cpu(), expected, rtol=0, atol=0)
            assert reader.rows_read - reads_before == 3 * (len(ids) - hits)
            assert stream.hits - hits_before == hits
    assert stream.requests == 12 and stream.hits == 6
    assert sum(w.numel() * w.element_size() for w in stream.bank) == 3 * 3 * 64 * 64 * 2

    class FailingSampler:
        model = torch.nn.Module()

        def sample(self, unused):
            assert stream.hits == stream.requests == 0
            stream._weights([2], device)
            assert stream.requests == 1 and stream.hits == 0
            raise ValueError("interrupted")

    FailingSampler.model.ssd_experts = stream
    try:
        sample_with_expert_cache(FailingSampler(), None)
    except ValueError as exc:
        assert str(exc) == "interrupted"
    else:
        raise AssertionError("sampler failure was lost")
    assert not stream.bank and not any(stream.ready)

    class Model(torch.nn.Module):
        local_num_heads = 1

        def forward(self):
            return self.ssd_experts._weights([0, 1, 4], device)

    class Sampler:
        model = Model()

        def sample(self, inputs):
            for step in inputs.video_t_list:
                weights = self.model()
                if step == 0:
                    reference = [w.clone() for w in weights]
                for got, expect in zip(weights, reference):
                    torch.testing.assert_close(got, expect, rtol=0, atol=0)
                if step < 2:
                    assert stream.hits == 0

    Sampler.model.ssd_experts = stream
    stream.cache_rows = 0
    stream.auto_cache = True
    inputs = SimpleNamespace(video_t_list=range(4), latent=torch.empty(0, device=device))
    row_bytes = 3 * 2 * 64**2
    for limit, expected_hits in [(2 * row_bytes, 4), (0, 0), (9 * row_bytes, 6)]:
        with patch("inferssd_magi2._auto_cache_budget", return_value=limit) as budget:
            sample_with_expert_cache(Sampler(), inputs)
            budget.assert_called_once_with(device)
        assert stream.requests == 12 and stream.hits == expected_hits
        assert stream.cache_rows == 0 and not stream.bank
        assert not Sampler.model._forward_hooks

    gib = 1024**3
    with (
        patch.object(torch.cuda, "mem_get_info", return_value=(14 * gib, 20 * gib)),
        patch.object(torch.cuda, "memory_reserved", return_value=5 * gib),
        patch.object(torch.cuda, "max_memory_reserved", return_value=7 * gib),
        patch.object(torch.cuda, "get_per_process_memory_fraction", return_value=0.5),
    ):
        assert _auto_cache_budget(device) == 2 * gib


def check_host_cache(path):
    shard = Shard(path)
    matrices = [shard.matrix("moe." + role, (15, 64, 64)) for role in ROLES]
    row_bytes = 2 * 64 * 64
    sources = [(f.fileno(), offset, row_bytes) for f, offset, _ in matrices]
    reader = _reader_from_env()
    # Only the high partition fits. One packed group spans the cache boundary.
    reader.configure(1024, [row_bytes] * 3, 4 * 3 * row_bytes, 1)
    with safe_open(path, framework="pt") as reference:
        for ids, expected_hits in [([0, 2, 3], 0), ([1, 2, 4], 1), ([2, 3, 4], 3)]:
            before = reader.stats
            packed = reader.experts(510, sources, ids)
            for role, data in zip(ROLES, packed):
                expected = reference.get_tensor("moe." + role)[ids]
                torch.testing.assert_close(torch.frombuffer(data, dtype=torch.bfloat16).view_as(expected),
                                           expected, rtol=0, atol=0)
            assert reader.stats["host_hits"] - before["host_hits"] == expected_hits
            assert reader.stats["ssd_matrix_rows"] - before["ssd_matrix_rows"] == 3 * (len(ids) - expected_hits)

        # Identical logical ids with a different source offset must miss. A
        # failed third-matrix read cannot publish the first two as an expert.
        before = reader.stats["host_hits"]
        other = [sources[1], sources[0], sources[2]]
        packed = reader.experts(510, other, [2])
        expected = reference.get_tensor("moe." + ROLES[1])[2]
        torch.testing.assert_close(torch.frombuffer(packed[0], dtype=torch.bfloat16).view_as(expected),
                                   expected, rtol=0, atol=0)
        assert reader.stats["host_hits"] == before
        fd, _, size = sources[2]
        try:
            reader.experts(510, [*sources[:2], (fd, os.fstat(fd).st_size, size)], [2])
        except RuntimeError as err:
            assert "short expert read" in str(err)
        else:
            raise AssertionError("short read was accepted")
        reader.experts(510, sources, [2])
        assert reader.stats["host_hits"] == before
    print("native host cache:", reader.stats, flush=True)
    reader.clear()
    assert reader.stats["host_resident_bytes"] == reader.stats["ssd_payload_bytes"] == 0


def check_packed_buffers(path, host_mib):
    from _magi2_ssd import Reader

    shard = Shard(path)
    matrices = [shard.matrix("moe." + role, (15, 64, 64)) for role in ROLES]
    row_bytes = 2 * 64 * 64
    sources = [(f.fileno(), offset, row_bytes) for f, offset, _ in matrices]
    reader = Reader(reuse_packed=True)
    reader.configure(15, [row_bytes] * 3, host_mib * 1024**2, 1)
    with safe_open(path, framework="pt") as ref:
        tensors = [ref.get_tensor("moe." + role) for role in ROLES]
        # Keep a tensor view, a memoryview and a bytearray alive over several reads.
        first = reader.experts(0, sources, [1, 3])
        held = [torch.frombuffer(first[0], dtype=torch.bfloat16), memoryview(first[1]), first[2]]
        del first
        for ids in ([3, 4], [1], [0, 1, 3, 4]):
            packed = reader.experts(0, sources, ids)
            for data, weights in zip(packed, tensors):
                assert len(data) == len(ids) * row_bytes
                torch.testing.assert_close(torch.frombuffer(data, dtype=torch.bfloat16).reshape(-1, 64, 64),
                                           weights[ids], rtol=0, atol=0)
            del packed, data
        # Normal sampler cleanup drops reader ownership while existing views remain valid.
        reader.clear()
        for value, weights in zip(held, tensors):
            t = value if isinstance(value, torch.Tensor) else torch.frombuffer(value, dtype=torch.bfloat16)
            torch.testing.assert_close(t.reshape(2, 64, 64), weights[[1, 3]], rtol=0, atol=0)


def check_preview_attention():
    from inferssd_magi2_attention import preview_attention

    # FP32 dense reference uses explicit sink logits, including two sinks with
    # different values. Check packed, unequal lengths and a query chunk boundary.
    for heads, kv_heads, packed, sink_count in [
        (24, 24, True, 1),
        (4, 2, False, 2),
        (4, 4, True, 0),
    ]:
        q = torch.randn(144, heads, 128, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(151, kv_heads, 128, device="cuda", dtype=q.dtype)
        v = torch.randn_like(k)
        sinks = torch.randn(sink_count, heads, device="cuda") if sink_count else None
        qbounds, kbounds = (
            ([0, 141, 144], [0, 138, 151]) if packed else ([0, 144], [0, 151])
        )
        cuq, cuk = [
            torch.tensor(a, device="cuda", dtype=torch.int32) if packed else None
            for a in (qbounds, kbounds)
        ]
        got = preview_attention(q, k, v, cuq, cuk, sinks, -1)
        expected = torch.empty_like(q, dtype=torch.float32)
        for qa, qb, ka, kb in zip(qbounds, qbounds[1:], kbounds, kbounds[1:]):
            keys, values = [
                t[ka:kb]
                .float()
                .repeat_interleave(heads // kv_heads, dim=1)
                .transpose(0, 1)
                for t in (k, v)
            ]
            scores = (q[qa:qb].float().transpose(0, 1) @ keys.transpose(1, 2)) / (
                128**0.5
            )
            if sinks is not None:
                scores = torch.cat(
                    (scores, sinks.T[:, None, :].expand(-1, qb - qa, -1)), dim=-1
                )
            expected[qa:qb] = (scores.softmax(-1)[:, :, : kb - ka] @ values).transpose(
                0, 1
            )
        err = (got.float() - expected).abs().max().item()
        print(
            f"preview attention: heads={heads} kv_heads={kv_heads} packed={packed} sinks={sink_count} "
            f"max_abs_vs_fp32={err:.6g}",
            flush=True,
        )
        torch.testing.assert_close(got.float(), expected, rtol=0.01, atol=0.005)


def check_transfer(root, weights, finite_cgroup):
    from gguf import GGMLQuantizationType, dequantize
    from pack_q4 import convert

    prefix = "layer.moe_mlp."
    source = root / "bf16"
    source.mkdir()
    original = {key.replace("moe.", prefix, 1): value for key, value in weights.items()}
    save_file(original, source / "model.safetensors")
    packed = root / "packed"
    convert(source, packed)
    packed_file = packed / "model.safetensors"
    ref = {}
    with safe_open(packed_file, framework="pt") as f:
        for key in original:
            data = f.get_tensor(key)
            if key[len(prefix):] in ROLES:
                ref[key] = torch.from_numpy(dequantize(data.numpy(), GGMLQuantizationType.Q4_0)).bfloat16()
            else:
                assert torch.equal(data, original[key])
                ref[key] = data
    reference = root / "reference.safetensors"
    save_file(ref, reference)
    with patch.dict(os.environ, INFERSSD_MAGI2_HEAD_PREFETCH="1", INFERSSD_MAGI2_HEAD_CHUNK="3",
                    INFERSSD_MAGI2_HOST_CACHE_MIB="2", INFERSSD_MAGI2_CACHE_MIB="0",
                    INFERSSD_MAGI2_PINNED_CACHE="1"):
        compare(reference, prefix[:-1], 3, 3, 0, 31, 3, 3, packed_file, finite_cgroup)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--layer-slice",
        type=Path,
        help="BF16 checkpoint with both full expert heads from layer 2",
    )
    p.add_argument("--host-cache", action="store_true", help="check RAM cache admission in a finite cgroup v2")
    p.add_argument("--transfer", action="store_true", help="check Q4_0 packing, GPU decode, and pinned chunk reuse")
    args = p.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.08)
    if torch.cuda.mem_get_info()[0] < 3 * 1024**3:
        raise RuntimeError("Validation needs 3 GiB free on the selected device")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    if args.layer_slice:
        compare(args.layer_slice, "block.layers.2.mlp.moe_mlp", 2, 2, 0, 9, 3, 6)
        compare(args.layer_slice, "block.layers.2.mlp.moe_mlp", 2, 1, 1, 3, 8, 6)
        compare(args.layer_slice, "block.layers.2.mlp.moe_mlp", 2, 2, 0, 512, 16, 6)
    else:
        check_preview_attention()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.safetensors"
            weights = {f"moe.{k}": torch.randn(15, 64, 64).bfloat16() for k in ROLES}
            weights.update(
                {
                    "moe.gate": torch.randn(15, 64),
                    "moe.router.expert_bias_ema": torch.randn(15),
                }
            )
            save_file(weights, path)
            if args.transfer:
                check_transfer(Path(tmp), weights, args.host_cache)
            for rank in (0, 1, 2):
                compare(path, "moe", 3, 2, rank, 9, 2, 3)
            if os.environ.get("INFERSSD_MAGI2_HEAD_PREFETCH") == "1":
                compare(path, "moe", 3, 3, 0, 9, 2, 3)
            check_row_cache(path)
            check_packed_buffers(path, 0)
            if args.host_cache:
                check_host_cache(path)
                check_packed_buffers(path, 1)
            # A short direct read at EOF must never turn into partial expert weights.
            shard = Shard(path)
            file, start, _ = shard.matrix("moe.W_up", (15, 64, 64))
            os.truncate(path, start + 11)
            from _magi2_ssd import Reader

            try:
                Reader().rows(file.fileno(), start, 8192, [0])
            except RuntimeError as exc:
                assert "short expert read" in str(exc), str(exc)
            else:
                raise AssertionError("truncated expert was accepted")


if __name__ == "__main__":
    main()
