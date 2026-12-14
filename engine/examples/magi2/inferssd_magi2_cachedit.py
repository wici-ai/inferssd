# SPDX-License-Identifier: Apache-2.0
"""Optional request-scoped Cache-DiT for the single-rank SandAI preview stack."""

import json
import os

import torch.distributed as dist


def sample_with_dit_cache(sampler, sampler_input, threshold):
    world_size = dist.get_world_size() if dist.is_initialized() else int(os.environ.get("WORLD_SIZE", "1"))
    if world_size != 1:
        raise ValueError("MAGI-2 Cache-DiT requires single-rank sampling")
    if os.environ.get("MAGI_COMPILE_COMPILE_MODE") != "NONE":
        raise ValueError("Set MAGI_COMPILE_COMPILE_MODE=NONE for MAGI-2 Cache-DiT")

    try:
        import cache_dit
    except ModuleNotFoundError as exc:
        if exc.name != "cache_dit":
            raise
        raise ModuleNotFoundError("MAGI-2 diffusion caching requires cache-dit==1.5.0") from exc

    block = sampler.model.block
    if cache_dit.BlockAdapter.is_cached(block):
        raise RuntimeError("MAGI-2 transformer block already has a cache attached")
    steps = len(sampler_input.video_t_list)
    adapter = cache_dit.BlockAdapter(
        transformer=block,
        blocks=[block.layers],
        forward_pattern=[cache_dit.ForwardPattern.Pattern_3],
        has_separate_cfg=False,
        check_forward_pattern=True,
    )
    # Preview's two leading and two trailing layers are dense. Route and read
    # intermediate MoE experts only when DBCache decides to execute those layers.
    config = cache_dit.DBCacheConfig(
        Fn_compute_blocks=2,
        Bn_compute_blocks=2,
        max_warmup_steps=1,
        max_continuous_cached_steps=1,
        residual_diff_threshold=threshold,
        num_inference_steps=steps,
    )
    try:
        cache_dit.enable_cache(adapter, cache_config=config)
        cache_dit.refresh_context(block, num_inference_steps=steps, verbose=False)
        result = sampler.sample(sampler_input)
        stats = cache_dit.summary(adapter, logging=False)
        hits = sorted({step for part in stats for step in part.cached_steps})
        print("[magi2] Cache-DiT " + json.dumps({
            "threshold": threshold, "steps": steps, "cached_steps_zero_based": hits,
            "skipped_layer_calls": len(hits) * (len(block.layers) - 4),
        }), flush=True)
        return result
    finally:
        # An early failure during adapter validation has attached no hooks.
        if cache_dit.BlockAdapter.is_normalized(adapter):
            cache_dit.disable_cache(adapter)
