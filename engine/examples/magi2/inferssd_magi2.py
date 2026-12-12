# SPDX-License-Identifier: Apache-2.0
"""Stream routed BF16 experts from SandAI's preview checkpoint on Linux."""

from bisect import bisect_left
from contextlib import contextmanager
import json
import math
import os

import torch
from safetensors import safe_open

from _magi2_ssd import Reader


class Shard:
    def __init__(self, path):
        # Validate and reopen the same inode for direct reads, even if a symlink moves.
        with open(path, "rb") as f:
            source = f"/proc/self/fd/{f.fileno()}"
            with safe_open(source, framework="pt") as tensors:
                header_size = int.from_bytes(f.read(8), "little")
                self.header = json.loads(f.read(header_size))
                self.data_start = 8 + header_size
                if not tensors.keys():
                    raise ValueError(f"Empty safetensors shard: {path}")
            self.file = open(
                source,
                "rb",
                buffering=0,
                opener=lambda path, flags: os.open(path, flags | os.O_DIRECT),
            )

    def matrix(self, key, expected, q4=False):
        meta = self.header[key]
        begin, end = meta["data_offsets"]
        dtype, stored, width = "BF16", expected, 2
        if q4:
            if expected[-1] % 32 or self.header.get("__metadata__", {}).get("inferssd_expert_quantization") != "Q4_0":
                raise ValueError(f"{key}: expected a marked Q4_0 expert matrix")
            dtype, stored, width = "U8", (*expected[:-1], expected[-1] // 32 * 18), 1
        if (
            meta["dtype"] != dtype
            or tuple(meta["shape"]) != stored
            or end - begin != width * math.prod(stored)
        ):
            raise ValueError(f"{key}: expected {dtype} {stored}, got {meta}")
        return self.file, self.data_start + begin, expected[1:]


class HeadSlot:
    def __init__(self, shapes, dtype, device):
        self.host = [torch.empty(s, dtype=dtype, pin_memory=True) for s in shapes]
        self.gpu = [torch.empty_like(t, device=device) for t in self.host]
        self.decoded = []
        self.copied = torch.cuda.Event()
        self.consumed = torch.cuda.Event()


class HeadPipeline:
    """Two transfer slots shared by every MoE layer on a rank."""
    def __init__(self, chunk=0):
        self.chunk = chunk
        self.stream = None
        self.slots = []
        self.layout = None
        self.next_slot = 0

    def clear(self):
        if self.stream is not None:
            self.stream.synchronize()
        self.slots.clear()
        self.stream = self.layout = None
        self.next_slot = 0

    @contextmanager
    def weights(self, layer, base, device):
        block = min(self.chunk or layer.experts, layer.experts)
        count = min(block, layer.experts - base % layer.experts)
        shapes = [(block, *shape) for shape in layer.storage_shapes]
        dtype = torch.uint8 if layer.q4 else torch.bfloat16
        if self.layout != (device, shapes, dtype):
            self.clear()
            self.stream = torch.cuda.Stream(device=device)
            with torch.cuda.stream(self.stream):
                self.slots = [HeadSlot(shapes, dtype, device) for _ in range(2)]
            self.layout = (device, shapes, dtype)
        compute = torch.cuda.current_stream(device)
        end = base + count
        layer.requests += count
        if layer.bank and layer.bank[0].device != device:
            layer.clear_cache()
        if end <= layer.cache_rows and layer.ready[base]:
            layer.hits += count
            compute.wait_stream(self.stream)
            weights = [t[base:end] for t in layer.bank]
            for t in weights:
                t.record_stream(compute)
            yield weights
            return

        slot = self.slots[self.next_slot]
        self.next_slot ^= 1
        # The CPU can refill pinned pages after DMA finishes, even while the
        # previous consumer of this slot's device weights is still running.
        slot.copied.synchronize()
        staging = [t[:count] for t in slot.host]
        if layer.direct_host:
            sources = layer.reader.transfer_source(layer, base, staging, self.stream)
        else:
            views = [t.view(torch.uint8).flatten().numpy() for t in staging]
            layer.reader.experts_into(layer.host_base, layer.host_sources, range(base, end), views)
            sources = staging
        with torch.cuda.stream(self.stream):
            if end <= layer.cache_rows:
                layer._ensure_bank(device)
            cached = end <= layer.cache_rows
            buffers = [t[:count] for t in slot.gpu]
            if cached and not layer.q4:
                buffers = [t[base:end] for t in layer.bank]
            self.stream.wait_event(slot.consumed)
            try:
                for dst, src in zip(buffers, sources):
                    dst.copy_(src, non_blocking=True)
            finally:
                slot.copied.record(self.stream)
            weights = buffers
            if layer.q4:
                from inferssd_magi2_q4 import decode

                if not cached and not slot.decoded:
                    slot.decoded = [torch.empty((block, *shape), dtype=torch.bfloat16, device=device)
                                    for _, _, shape in layer.matrices]
                weights = [t[base:end] for t in layer.bank] if cached else [t[:count] for t in slot.decoded]
                for src, dst in zip(buffers, weights):
                    decode(src, dst)
            if cached:
                layer.ready[base] = 1
        compute.wait_stream(self.stream)
        try:
            for t in weights:
                t.record_stream(compute)
            yield weights
        finally:
            slot.consumed.record(compute)


class ExpertBatch:
    def __init__(self, reader, matrices, first_head, real_heads, experts, batch, cache_rows=0, host_base=None,
                 q4=False, direct_host=False):
        self.reader = reader
        self.matrices = matrices
        self.host_base = host_base
        self.q4 = q4
        self.direct_host = direct_host
        self.host_sources = []
        self.storage_shapes = []
        for f, offset, shape in matrices:
            stored = (*shape[:-1], shape[-1] // 32 * 18) if q4 else shape
            self.storage_shapes.append(stored)
            size = math.prod(stored) * (1 if q4 else 2)
            self.host_sources.append((f.fileno(), offset + first_head * experts * size, size))
        self.first_head = first_head
        self.real_heads = real_heads
        self.experts = experts
        self.batch = batch
        self.cache_rows = cache_rows
        self.auto_cache = False
        self.pipeline = None
        self.requests = 0
        self.hits = 0
        self.clear_cache()

    def clear_cache(self):
        self.bank = []
        self.ready = bytearray(self.cache_rows)

    def _read(self, group, device):
        if self.host_base is not None:
            packed = self.reader.experts(self.host_base, self.host_sources, group)
            return [
                torch.frombuffer(data, dtype=torch.bfloat16).view(len(group), *shape).to(device)
                for data, (_, _, shape) in zip(packed, self.matrices)
            ]
        rows = [self.first_head * self.experts + i for i in group]
        weights = []
        for file, offset, shape in self.matrices:
            data = self.reader.rows(file.fileno(), offset, 2 * math.prod(shape), rows)
            weights.append(
                torch.frombuffer(data, dtype=torch.bfloat16).view(len(rows), *shape).to(device)
            )
        return weights

    def _ensure_bank(self, device):
        if self.bank and self.bank[0].device != device:
            self.clear_cache()
        if not self.bank:
            try:
                self.bank = [
                    torch.empty((self.cache_rows, *shape), device=device, dtype=torch.bfloat16)
                    for _, _, shape in self.matrices
                ]
            except torch.cuda.OutOfMemoryError:
                if not self.auto_cache:
                    raise
                # Another CUDA client may have taken memory since calibration.
                self.cache_rows = 0
                self.clear_cache()

    def _weights(self, group, device):
        self.requests += len(group)
        if group[0] >= self.cache_rows:
            return self._read(group, device)
        self._ensure_bank(device)
        if not self.bank:
            return self._read(group, device)

        # The caller supplies sorted rank-local expert ids. Only the prefix of
        # this group fits the rank's pinned rows. Uncached rows still stream.
        split = bisect_left(group, self.cache_rows)
        cached = group[:split]
        missing = [i for i in cached if not self.ready[i]]
        self.hits += len(cached) - len(missing)
        if missing:
            loaded = self._read(missing, device)
            ids = torch.tensor(missing, device=device, dtype=torch.long)
            for bank, values in zip(self.bank, loaded):
                bank.index_copy_(0, ids, values)
            for i in missing:
                self.ready[i] = 1
            if len(missing) == len(group):
                return loaded

        if cached[-1] - cached[0] + 1 == len(cached):
            weights = [bank[cached[0] : cached[-1] + 1] for bank in self.bank]
        else:
            ids = torch.tensor(cached, device=device, dtype=torch.long)
            weights = [bank.index_select(0, ids) for bank in self.bank]
        if split < len(group):
            tail = self._read(group[split:], device)
            weights = [torch.cat((a, b)) for a, b in zip(weights, tail)]
        return weights

    @torch.no_grad()
    def __call__(self, x, probs, ids):
        from inference.flash_mh_moe.route import flash_mh_moe_global_sort
        from inference.flash_mh_moe.triton.mh_moe_fwd import (
            mh_moe_fwd_func,
            _scatter_back,
        )

        gather, sorted_probs, offsets = flash_mh_moe_global_sort(
            probs, ids, self.experts
        )
        if not gather.numel():
            return torch.zeros_like(x)
        num_heads, dim = x.shape[1:]
        bounds = offsets.tolist()
        by_route = x.new_zeros((gather.numel(), dim))

        def compute(head, lo, hi, group_offsets, weights):
            # One expanded input per route keeps the final reduction order unchanged.
            inputs = x[:, head : head + 1].index_select(0, gather[lo:hi].long())
            local_ids = torch.arange(hi - lo, device=x.device, dtype=torch.int32)
            values = mh_moe_fwd_func(
                inputs, local_ids, sorted_probs[lo:hi], group_offsets, *weights, deterministic=False
            )
            by_route[lo:hi].copy_(values[:, 0])

        for head in range(min(num_heads, self.real_heads - self.first_head)):
            base = head * self.experts
            if self.pipeline is not None:
                chunk = self.pipeline.chunk or self.experts
                for first in range(base, base + self.experts, chunk):
                    end = min(first + chunk, base + self.experts)
                    lo, hi = bounds[first], bounds[end]
                    if hi > lo:
                        with self.pipeline.weights(self, first, x.device) as weights:
                            compute(head, lo, hi, offsets[first : end + 1] - lo, weights)
                continue
            active = [
                i for i in range(base, base + self.experts) if bounds[i] < bounds[i + 1]
            ]
            for start in range(0, len(active), self.batch):
                group = active[start : start + self.batch]
                weights = self._weights(group, x.device)
                lo, hi = bounds[group[0]], bounds[group[-1] + 1]
                group_offsets = offsets.new_tensor(
                    [bounds[i] - lo for i in group] + [hi - lo]
                )
                compute(head, lo, hi, group_offsets, weights)
        # Fold all batches once, in the order used by the resident deterministic path.
        return _scatter_back(
            by_route, x, gather, offsets, num_heads * self.experts, num_heads
        )


def _set_cache_budget(layers, budget):
    remaining = budget
    for layer in layers:
        stream = layer.ssd_experts
        heads = max(0, min(layer.local_num_heads, stream.real_heads - stream.first_head))
        row_bytes = sum(2 * math.prod(shape) for _, _, shape in stream.matrices)
        stream.cache_rows = min(heads * stream.experts, remaining // row_bytes)
        if stream.pipeline is not None:
            stream.cache_rows -= stream.cache_rows % stream.experts
        remaining -= stream.cache_rows * row_bytes
        stream.clear_cache()
    return budget - remaining


def _auto_cache_budget(device):
    free, total = torch.cuda.mem_get_info(device)
    reserved = torch.cuda.memory_reserved(device)
    peak = torch.cuda.max_memory_reserved(device)
    limit = int(total * torch.cuda.get_per_process_memory_fraction(device))
    # Keep the first forward's workspace plus room for later routing variation.
    headroom = max(1024**3, total // 20)
    return max(0, min(free, limit - reserved) - (peak - reserved) - headroom)


def _reader_from_env():
    def flag(name):
        value = os.environ.get(name, "0")
        if value not in ("0", "1"):
            raise ValueError(f"{name} must be 0 or 1")
        return value == "1"

    read_run = int(os.environ.get("INFERSSD_MAGI2_READ_RUN", "1"))
    if not 1 <= read_run <= 32:
        raise ValueError("INFERSSD_MAGI2_READ_RUN must be between 1 and 32")
    return Reader(reuse_packed=flag("INFERSSD_MAGI2_REUSE_PACKED"),
                  reuse_staging=flag("INFERSSD_MAGI2_REUSE_STAGING"), read_run=read_run)


def bind_experts(model, weight_map, module_type, rank, batch):
    if batch <= 0:
        raise ValueError("INFERSSD_MAGI2_BATCH must be a positive expert count")
    setting = os.environ.get("INFERSSD_MAGI2_CACHE_MIB", "0")
    cache_mib = 0 if setting == "auto" else int(setting)
    if cache_mib < 0:
        raise ValueError("INFERSSD_MAGI2_CACHE_MIB must be nonnegative")
    host_setting = os.environ.get("INFERSSD_MAGI2_HOST_CACHE_MIB", "auto")
    host_budget = (2**64 - 1) if host_setting == "auto" else int(host_setting) * 1024**2
    if not 0 <= host_budget < 2**64:
        raise ValueError("INFERSSD_MAGI2_HOST_CACHE_MIB must be auto or a nonnegative MiB budget")
    reader = _reader_from_env()
    mode = os.environ.get("INFERSSD_MAGI2_HEAD_PREFETCH", "0")
    if mode not in ("0", "1"):
        raise ValueError("INFERSSD_MAGI2_HEAD_PREFETCH must be 0 or 1")
    chunk = int(os.environ.get("INFERSSD_MAGI2_HEAD_CHUNK", "0"))
    pinned = os.environ.get("INFERSSD_MAGI2_PINNED_CACHE", "0")
    if chunk < 0 or pinned not in ("0", "1") or (mode == "0" and (chunk or pinned == "1")):
        raise ValueError("head chunking and pinned cache require head prefetch and a nonnegative chunk size")
    pipeline = HeadPipeline(chunk) if mode == "1" else None
    shards = {}
    plans = []
    # Resolve every layer before changing the model's state_dict.
    for name, layer in model.named_modules():
        if not isinstance(layer, module_type):
            continue
        matrices = []
        real_rows = layer.num_heads * layer.num_experts
        formats = set()
        for role in ("W_gate", "W_up", "W_down"):
            key = f"{name}.{role}"
            path = weight_map[key]
            if path not in shards:
                shards[path] = Shard(path)
            q4 = shards[path].header[key]["dtype"] == "U8"
            formats.add(q4)
            matrices.append(shards[path].matrix(key, (real_rows, *getattr(layer, role).shape[1:]), q4=q4))
        if len(formats) != 1 or (q4 and pipeline is None):
            raise ValueError("Q4_0 requires three packed expert matrices and INFERSSD_MAGI2_HEAD_PREFETCH=1")
        plans.append((layer, matrices, q4))
    if not plans:
        raise ValueError("MAGI-2 preview checkpoint has no multi-head MoE layers")
    local_rows = [
        max(0, min(layer.local_num_heads, layer.num_heads - rank * layer.local_num_heads)) * layer.num_experts
        for layer, _, _ in plans
    ]
    if sum(local_rows):
        largest = [max(math.prod(m[k][2]) // 32 * 18 if q else 2 * math.prod(m[k][2])
                       for _, m, q in plans) for k in range(3)]
        reader.configure(sum(local_rows), largest, host_budget, int(os.environ.get("LOCAL_WORLD_SIZE", "1")))
    if pinned == "1":
        from inferssd_magi2_pinned import PinnedHeadReader

        reader = PinnedHeadReader(reader, sum(local_rows))
    host_base = 0
    for (layer, matrices, q4), count in zip(plans, local_rows):
        first_head = rank * layer.local_num_heads
        layer.ssd_experts = ExpertBatch(
            reader,
            matrices,
            first_head,
            layer.num_heads,
            layer.num_experts,
            batch,
            host_base=host_base,
            q4=q4,
            direct_host=pinned == "1",
        )
        host_base += count
        layer.ssd_experts.pipeline = pipeline
        layer.ssd_experts.auto_cache = setting == "auto"
        for role in ("W_gate", "W_up", "W_down"):
            layer.register_parameter(role, None)
    _set_cache_budget([layer for layer, _, _ in plans], cache_mib * 1024**2)


def sample_with_expert_cache(sampler, sampler_input):
    """Keep routed rows for one denoise request and release them before decoding."""
    modules = [
        layer for layer in sampler.model.modules()
        if isinstance(getattr(layer, "ssd_experts", None), ExpertBatch)
    ]
    layers = [layer.ssd_experts for layer in modules]
    for layer in layers:
        layer.clear_cache()
        layer.requests = layer.hits = 0
    reader = layers[0].reader if layers and layers[0].host_base is not None else None
    if reader is not None:
        reader.clear()
    hook = None
    try:
        capture = os.environ.get("INFERSSD_MAGI2_CAPTURE_INPUTS")
        replay = os.environ.get("INFERSSD_MAGI2_REPLAY_INPUTS")
        if capture or replay:
            from inferssd_magi2_replay import replay_inputs

            sampler_input = replay_inputs(sampler_input, capture, replay)
        if layers and layers[0].auto_cache and len(sampler_input.video_t_list) > 2:
            def size_after_first_forward(_model, _args, _output):
                hook.remove()
                budget = _auto_cache_budget(sampler_input.latent.device)
                assigned = _set_cache_budget(modules, budget)
                print(
                    f"[magi2] rank={os.environ.get('RANK', '0')} auto expert cache "
                    f"budget_MiB={budget // 1024**2} assigned_MiB={assigned // 1024**2} "
                    f"slots={sum(layer.cache_rows for layer in layers)}",
                    flush=True,
                )

            hook = sampler.model.register_forward_hook(size_after_first_forward)
        threshold = float(os.environ.get("INFERSSD_MAGI2_CACHE_DIT_THRESHOLD", "0"))
        if not math.isfinite(threshold) or threshold < 0:
            raise ValueError("INFERSSD_MAGI2_CACHE_DIT_THRESHOLD must be finite and nonnegative")
        if threshold:
            from inferssd_magi2_cachedit import sample_with_dit_cache

            return sample_with_dit_cache(sampler, sampler_input, threshold)
        return sampler.sample(sampler_input)
    finally:
        if hook is not None:
            hook.remove()
        requests = sum(layer.requests for layer in layers)
        hits = sum(layer.hits for layer in layers)
        if layers and layers[0].pipeline is not None:
            layers[0].pipeline.clear()
        for layer in layers:
            if layer.auto_cache:
                layer.cache_rows = 0
            layer.clear_cache()
        if reader is not None:
            stats = reader.stats
            reader.clear()
            print(f"[magi2] host expert cache {json.dumps(stats)}", flush=True)
        print(
            f"[magi2] rank={os.environ.get('RANK', '0')} expert cache "
            f"hits={hits} requests={requests} misses={requests - hits} "
            f"hit_rate={hits / requests if requests else 0:.2%}",
            flush=True,
        )
