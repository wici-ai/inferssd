# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 uses the normal measured planner to prepare its native arguments."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
from test_launch_strategy import X86_DRIVE, X86_FILE, X86_GPU, runtime_record
from test_strategy_inputs import muse_like, recorded_facts

from inferssd.app import magi2
from inferssd.configuration.settings import parse
from inferssd.launch.types import Reply
from inferssd.machine.characteristics import dumps, load


@pytest.fixture
def preview(monkeypatch, tmp_path):
    model = tmp_path / "preview.safetensors.index.json"
    weights = tmp_path / "preview-01.safetensors"
    weights.touch()
    model.write_text(json.dumps({"weight_map": {"a": weights.name, "b": weights.name}}))
    # One eligible card is full and another can hold the graph.
    devices = [
        {"name": "CUDA0", "backend": "CUDA", "free_bytes": 30 << 30},
        {"name": "CUDA1", "backend": "CUDA", "free_bytes": 24 << 30},
    ]
    second_gpu = "GPU-00000000-0000-4000-8000-000000000017"
    characteristics = load(X86_FILE)
    identity = dict(characteristics["identity"]["hard"]["gpus"][0], uuid=second_gpu)
    characteristics["identity"]["hard"]["gpus"].append(identity)
    measured = deepcopy(characteristics["gpus"][0])
    measured.update(uuid=second_gpu, index=1, name="second card", pci_bus_id="0000:02:00.0")
    for mode, rate in (("pinned", 3.3e9), ("pageable", 2.1e9)):
        for copy in measured["h2d"][mode]:
            copy["Bps"] = rate
    characteristics["gpus"].append(measured)

    def inspect(argv, **kwargs):
        assert argv == [
            "native",
            "--model-facts",
            "--model",
            str(model.resolve()),
            "--width",
            "16",
            "--height",
            "16",
            "--steps",
            "1",
        ]
        facts = recorded_facts(*muse_like(), path=str(model))
        found = {
            "model": facts,
            "cpu": "CPU",
            "devices": devices,
            "minimum_workspace_bytes": 1 << 30,
            "checkpoint_format": "BF16",
        }
        return SimpleNamespace(stdout=json.dumps(found), returncode=0)

    class Artifacts:
        strategy_host = None

        def __init__(self, inputs, *, host, machine):
            self.machine = machine

        def __call__(self, fact):
            if fact.name == "machine_characteristics":
                return Reply(self.machine)
            if fact.name == "model_drive_key":
                assert fact.arguments == (str(model.resolve()), str(weights.resolve()))
                return Reply(X86_DRIVE)
            assert fact.name == "runtime_facts"
            live = runtime_record(gpus=((second_gpu, 24 << 30, 1), (X86_GPU, 256 << 20, 0)))
            # Native CUDA order can differ from the management readings.
            live["cuda_uuids"] = [X86_GPU, second_gpu]
            return Reply(live)

    monkeypatch.setattr(magi2, "host_platform", lambda: "linux")
    monkeypatch.setattr(magi2, "run_captured", inspect)
    monkeypatch.setattr(magi2, "characteristics", lambda *args: dumps(characteristics))
    monkeypatch.setattr(magi2, "LiveArtifacts", Artifacts)
    monkeypatch.setattr(magi2, "memory_limit_bytes", lambda host: 48 << 30)
    return model, devices


def test_preview_uses_planned_device_pools_and_settings(preview, tmp_path):
    model, _ = preview
    args = magi2.planned_arguments("native", model, 16, 16, 1, None, None, None, tmp_path)
    native = dict(zip(args[::2], args[1::2]))
    assert native["--device"] == "CUDA1"
    assert int(native["--threads"]) > 0 and int(native["--batch-threads"]) == 60
    settings = parse((tmp_path / "preview.ssd").read_text())
    assert settings.at("cpu.io_cpus").value == (60,)
    costs = dict(settings.at("place.costs").value)
    assert costs["link_gbps"] == 3.3
    assert costs["pageable_gbps"] == 2.1
    assert "second card host-to-device" in settings.at("place.costs").receipt
    assert "drive_gbps" in costs
    assert settings.at("vram.reserve_mib").value == 1024


def test_preview_respects_explicit_threads_and_ssd_settings(preview, tmp_path):
    model, _ = preview
    path = tmp_path / "input.ssd"
    path.write_text("inferssd-settings 1\nvram.budget = 0\n")
    args = magi2.planned_arguments("native", model, 16, 16, 1, path, "CPU", 2, tmp_path)
    native = dict(zip(args[::2], args[1::2]))
    assert native["--device"] == "CPU"
    assert native["--threads"] == native["--batch-threads"] == "2"
    assert parse((tmp_path / "preview.ssd").read_text()).at("vram.budget").value == 0
    with pytest.raises(ValueError, match="device CUDA0 cannot run this graph"):
        magi2.planned_arguments("native", model, 16, 16, 1, None, "CUDA0", None, tmp_path)


def test_preview_keeps_dense_gpu_graph_when_experts_need_cpu(preview, tmp_path):
    model, devices = preview
    devices[1]["gpu_experts"] = False
    args = magi2.planned_arguments("native", model, 16, 16, 1, None, None, None, tmp_path)
    native = dict(zip(args[::2], args[1::2]))
    assert native["--device"] == "CUDA1"
    assert parse((tmp_path / "preview.ssd").read_text()).at("vram.budget").value == 0
