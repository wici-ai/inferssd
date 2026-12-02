# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 uses the normal measured planner to prepare its native arguments."""

import json
from types import SimpleNamespace

import pytest
from test_launch_strategy import X86_DRIVE, X86_FILE, runtime_record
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
        {"name": "CUDA0", "backend": "CUDA", "free_bytes": 256 << 20},
        {"name": "CUDA1", "backend": "CUDA", "free_bytes": 24 << 30},
    ]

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
            return Reply(runtime_record())

    monkeypatch.setattr(magi2, "host_platform", lambda: "linux")
    monkeypatch.setattr(magi2, "run_captured", inspect)
    monkeypatch.setattr(magi2, "characteristics", lambda *args: dumps(load(X86_FILE)))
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
    assert "drive_gbps" in dict(settings.at("place.costs").value)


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
