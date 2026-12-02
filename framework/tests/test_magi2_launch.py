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

SECOND_GPU = "GPU-00000000-0000-4000-8000-000000000017"


@pytest.fixture(params=("CUDA", "ROCm"))
def preview(monkeypatch, tmp_path, request):
    backend = request.param
    model = tmp_path / "preview.safetensors.index.json"
    weights = tmp_path / "preview-01.safetensors"
    weights.touch()
    model.write_text(json.dumps({"weight_map": {"a": weights.name, "b": weights.name}}))
    # One eligible card is full and another can hold the graph.
    devices = [
        {"name": f"{backend}0", "backend": backend, "free_bytes": 30 << 30},
        {"name": f"{backend}1", "backend": backend, "free_bytes": 24 << 30},
    ]
    characteristics = load(X86_FILE)
    identities = characteristics["identity"]["hard"]["gpus"]
    identities[0]["backend"] = backend
    identities.append(dict(identities[0], uuid=SECOND_GPU))
    measured = deepcopy(characteristics["gpus"][0])
    measured.update(uuid=SECOND_GPU, index=1, name="second card", pci_bus_id="0000:02:00.0")
    for mode, rate in (("pinned", 3.3e9), ("pageable", 2.1e9)):
        for copy in measured["h2d"][mode]:
            copy["Bps"] = rate
    characteristics["gpus"].append(measured)
    facts = recorded_facts(*muse_like(), path=str(model))
    native_facts = {
        "model": facts,
        "cpu": "CPU",
        "devices": devices,
        "minimum_workspace_bytes": 1 << 30,
        "checkpoint_format": "BF16",
    }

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
        return SimpleNamespace(stdout=json.dumps(native_facts), returncode=0)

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
            devices_by_ordinal = ((X86_GPU, 8 << 30, 0), (SECOND_GPU, 16 << 30, 1))
            live = runtime_record(gpus=devices_by_ordinal)
            for card in live["gpus"]:
                card["backend"] = backend
            if backend == "CUDA":
                # CUDA's returned GPU rows can be in management order.
                live["cuda_uuids"] = [X86_GPU, SECOND_GPU]
                live["gpus"].reverse()
            return Reply(live)

    monkeypatch.setattr(magi2, "host_platform", lambda: "linux")
    monkeypatch.setattr(magi2, "run_captured", inspect)
    monkeypatch.setattr(magi2, "characteristics", lambda *args: dumps(characteristics))
    monkeypatch.setattr(magi2, "LiveArtifacts", Artifacts)
    monkeypatch.setattr(magi2, "memory_limit_bytes", lambda host: 48 << 30)
    receipts = []
    plan = magi2.plan

    def record(*args, **kwargs):
        result = plan(*args, **kwargs)
        receipts.append(result.receipt)
        return result

    monkeypatch.setattr(magi2, "plan", record)
    return backend, model, native_facts, receipts


def test_preview_uses_planned_device_pools_and_settings(preview, tmp_path):
    backend, model, found, receipts = preview
    found["minimum_workspace_bytes"] = (10 << 30) - found["model"]["dense_bytes"]
    args = magi2.planned_arguments("native", model, 16, 16, 1, None, None, None, tmp_path)
    native = dict(zip(args[::2], args[1::2]))
    assert native["--device"] == f"{backend}1"
    assert receipts[-1]["device_uuid"] == SECOND_GPU
    assert int(native["--threads"]) > 0 and int(native["--batch-threads"]) == 60
    settings = parse((tmp_path / "preview.ssd").read_text())
    assert settings.at("cpu.io_cpus").value == (60,)
    costs = dict(settings.at("place.costs").value)
    assert costs["link_gbps"] == 3.3
    assert costs["pageable_gbps"] == 2.1
    assert "second card host-to-device" in settings.at("place.costs").receipt
    assert "drive_gbps" in costs
    assert settings.at("vram.reserve_mib").value == 1024
    # The second GPU still shows 16 GiB free, but is already working for another process.
    found["minimum_workspace_bytes"] = (31 << 29) - found["model"]["dense_bytes"]
    rejected = magi2.planned_arguments("native", model, 16, 16, 1, None, None, None, tmp_path)
    assert dict(zip(rejected[::2], rejected[1::2]))["--device"] == "CPU"


def test_preview_respects_explicit_threads_and_ssd_settings(preview, tmp_path):
    backend, model, found, _ = preview
    found["minimum_workspace_bytes"] = (10 << 30) - found["model"]["dense_bytes"]
    path = tmp_path / "input.ssd"
    path.write_text("inferssd-settings 1\nvram.budget = 0\n")
    args = magi2.planned_arguments("native", model, 16, 16, 1, path, "CPU", 2, tmp_path)
    native = dict(zip(args[::2], args[1::2]))
    assert native["--device"] == "CPU"
    assert native["--threads"] == native["--batch-threads"] == "2"
    assert parse((tmp_path / "preview.ssd").read_text()).at("vram.budget").value == 0
    with pytest.raises(ValueError, match=f"device {backend}0 cannot run this graph"):
        magi2.planned_arguments("native", model, 16, 16, 1, None, f"{backend}0", None, tmp_path)


def test_preview_keeps_dense_gpu_graph_when_experts_need_cpu(preview, tmp_path):
    backend, model, found, _ = preview
    found["devices"][1]["gpu_experts"] = False
    found["minimum_workspace_bytes"] = (10 << 30) - found["model"]["dense_bytes"]
    args = magi2.planned_arguments("native", model, 16, 16, 1, None, None, None, tmp_path)
    native = dict(zip(args[::2], args[1::2]))
    assert native["--device"] == f"{backend}1"
    assert parse((tmp_path / "preview.ssd").read_text()).at("vram.budget").value == 0
