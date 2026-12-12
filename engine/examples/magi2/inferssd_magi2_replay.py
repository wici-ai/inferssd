# SPDX-License-Identifier: Apache-2.0
"""Capture or replay the inputs to a single-rank text-to-video denoiser."""
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from safetensors import safe_open
from safetensors.torch import save_file


_FIELDS = ("latent", "audio_latent", "txt_feat", "null_txt_feat")


def replay_inputs(request, capture, replay):
    if capture and replay:
        raise ValueError("select either capture or replay")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("input replay requires a single rank")
    for name in ("ref_image_feat", "ref_video_feat", "ref_audio_feat"):
        ref = getattr(request, name)
        if ref is not None and ref.numel():
            raise ValueError("input replay supports text-only conditioning")

    metadata = {"format": "magi2-sandai-inputs-v1", "cfg": json.dumps(asdict(request.cfg_config), sort_keys=True)}
    for name in ("audio_t_list", "video_t_list"):
        metadata[name] = json.dumps([float(t) for t in getattr(request, name)])
    if capture:
        path = Path(capture)
        tensors = {name: getattr(request, name).detach().cpu().contiguous() for name in _FIELDS}
        # Publish only a complete file and refuse to replace an existing fixture.
        with TemporaryDirectory(dir=path.parent) as directory:
            stage = Path(directory) / "inputs.safetensors"
            save_file(tensors, stage, metadata=metadata)
            os.link(stage, path)
        return request

    inputs = {}
    with safe_open(replay, framework="pt", device="cpu") as fixture:
        if set(fixture.keys()) != set(_FIELDS) or fixture.metadata() != metadata:
            raise ValueError("fixture does not match the requested schedule or conditioning settings")
        for name in _FIELDS:
            expected = getattr(request, name)
            tensor = fixture.get_tensor(name)
            if tensor.shape != expected.shape or tensor.dtype != expected.dtype:
                raise ValueError(f"fixture shape or dtype mismatch for {name}")
            inputs[name] = tensor.to(expected.device)
    return replace(request, **inputs)
