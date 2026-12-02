# SPDX-License-Identifier: Apache-2.0
"""Adapt MAGI-2 Preview's native facts to the shared launch planner."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Optional

from inferssd.app.command import physical_memory
from inferssd.configuration.settings import host_platform, parse
from inferssd.launch.live import LiveArtifacts, NativeHost
from inferssd.launch.machine import MachineSource, characteristics
from inferssd.launch.resources import executable, installed_resources, probe_paths, read_resources
from inferssd.launch.typed import materialized_settings, threadpools
from inferssd.launch.types import Fact, LaunchInput, Reply, State, Threads
from inferssd.platform.captured_command import run_captured
from inferssd.strategy.derive import Device, WholeGraph
from inferssd.strategy.inputs import memory_limit_bytes, model_facts_from, read_runtime
from inferssd.strategy.launch import plan


class _LiveStrategy(State):
    """Serve the same observations as a typed launch, directly for the media command."""

    def __init__(self, inputs: LaunchInput, artifacts: LiveArtifacts) -> None:
        super().__init__(inputs, {})
        self.artifacts = artifacts

    def ask(self, name: str, *arguments: str) -> Reply:
        return self.artifacts(Fact(name, arguments))


def planned_arguments(
    native: str,
    model: Path,
    width: int,
    height: int,
    steps: int,
    settings_file: Optional[Path],
    device: Optional[str],
    threads: Optional[int],
    staging: Path,
    *,
    text_encoder: Optional[Path] = None,
    prompt_file: Optional[Path] = None,
    negative_prompt_file: Optional[Path] = None,
) -> tuple[str, ...]:
    platform = host_platform()
    model = model.expanduser().resolve(strict=True)
    command = [
        native,
        "--model-facts",
        "--model",
        str(model),
        "--width",
        str(width),
        "--height",
        str(height),
        "--steps",
        str(steps),
    ]
    if text_encoder is not None and prompt_file is not None:
        command.extend(("--text-encoder", str(text_encoder), "--prompt-file", str(prompt_file)))
        if negative_prompt_file is not None:
            command.extend(("--negative-prompt-file", str(negative_prompt_file)))
    result = run_captured(command, timeout=120)
    if result.returncode:
        detail = result.stderr.strip().splitlines()
        raise ValueError(detail[-1] if detail else "native Preview checkpoint inspection failed")
    found = json.loads(result.stdout)
    facts = model_facts_from(found["model"])
    # The native reader validated the shards. Resolve their paths for the shared drive profile,
    # including models whose index and shard symlinks live on different storage.
    weights = json.loads(model.read_text(encoding="utf-8"))["weight_map"]
    paths = (
        str(model),
        *dict.fromkeys(str((model.parent / shard).resolve()) for shard in weights.values()),
    )
    facts = replace(facts, paths=paths)
    candidates = tuple(Device(**candidate) for candidate in found["devices"])
    graph = WholeGraph(
        found["cpu"], candidates, facts.dense_bytes + found["minimum_workspace_bytes"], device
    )
    gpu_backends = tuple(dict.fromkeys(candidate.backend for candidate in candidates))
    probes = probe_paths(platform, native, None, "", os.path.isfile)
    machine = characteristics(MachineSource(), platform, paths, probes)
    inputs = LaunchInput("", tuple(os.environ.items()), profile="magi2-preview", mode="video")
    artifacts = LiveArtifacts(inputs, host=NativeHost(), machine=machine)
    memory = memory_limit_bytes(artifacts.strategy_host) or physical_memory()
    settings = parse(
        settings_file.read_text(encoding="utf-8") if settings_file is not None else None,
        str(settings_file) if settings_file is not None else "",
        platform=platform,
    )
    state = _LiveStrategy(inputs, artifacts)
    planned = plan(
        state,
        platform,
        memory,
        paths,
        lambda: facts,
        settings,
        Threads(threads, threads),
        gpu_backends,
        whole_graph=graph,
    )
    for message in state.outputs:
        print(message.text, end="", file=sys.stderr)
    pools = threadpools(planned.threads, platform)
    decode, batch = pools.decode, pools.batch
    if decode is None or batch is None:
        default = min(256, max(1, len(read_runtime(host=artifacts.strategy_host).cpus)))
        decode, batch = decode or default, batch or default
    assert planned.device is not None
    print(
        f"inferssd launch: MAGI-2 {found['checkpoint_format']} on {planned.device}, "
        f"decode threads {decode}, batch threads {batch} ({planned.receipt['device_reason']})",
        file=sys.stderr,
        flush=True,
    )

    rendered = staging / "preview.ssd"
    denoiser_settings = planned.settings
    if planned.device == graph.cpu:
        denoiser_settings = replace(
            denoiser_settings,
            entries=tuple(
                entry for entry in denoiser_settings.entries if entry.key != "vram.reserve_mib"
            ),
        )
    rendered.write_text(materialized_settings(denoiser_settings), encoding="utf-8")
    reserve = settings.at("vram.reserve_mib")
    arguments = [
        "--device",
        planned.device,
        "--threads",
        str(decode),
        "--batch-threads",
        str(batch),
        "--ssd-settings",
        str(rendered),
        "--encoder-vram-reserve-mib",
        "auto" if reserve.origin == "default" else str(reserve.value),
    ]
    if planned.dense_device_budget_bytes is not None:
        arguments.extend(("--dense-device-budget", str(planned.dense_device_budget_bytes)))
    for flag, ids in (("--cpu-mask", pools.cpus), ("--decode-cpu-mask", pools.decode_cpus)):
        if ids:
            arguments.extend((flag, hex(sum(1 << cpu for cpu in ids))))
    return tuple(arguments)


def launch(arguments: Sequence[str]) -> int:
    descriptor = installed_resources()
    deployment = read_resources(descriptor)
    folder = Path(deployment.binary).parent
    runner = folder / "run-magi2-preview.py"
    native = folder / executable(host_platform(), "inferssd-magi2-preview")
    if not runner.is_file() or not native.is_file():
        raise FileNotFoundError("this InferSSD build does not include MAGI-2 Preview")
    result = subprocess.run(
        [sys.executable, str(runner), *arguments, "--native", str(native)], check=False
    )
    return result.returncode
