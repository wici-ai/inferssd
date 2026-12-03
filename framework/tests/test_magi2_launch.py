# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 uses the normal measured planner to prepare its native arguments."""

import json
import sys
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
from test_launch_strategy import X86_DRIVE, X86_FILE, X86_GPU
from test_machine_identity import ROCMINFO, amd_card, kfd, ok, write
from test_strategy_inputs import RuntimeHost, engine_facts, linux_runtime, muse_like
from test_windows_platform import FakeSystem, WindowsHost

from inferssd.app import command as app_command
from inferssd.app import magi2
from inferssd.configuration.settings import parse
from inferssd.contracts import ContractError
from inferssd.launch.live import LiveArtifacts
from inferssd.launch.types import Reply, Threads
from inferssd.machine.characteristics import dumps, load
from inferssd.platform.policy import Policy
from inferssd.strategy.derive import Device, WholeGraph, place_graph
from inferssd.strategy.inputs import GPUState, read_runtime

SECOND_GPU = "GPU-00000000-0000-4000-8000-000000000017"


def preview_arguments(*args, **kwargs):
    return magi2.plan_launch(*args, **kwargs).arguments


def native_dense_bytes(found):
    return sum(tensor["bytes"] for tensor in found["model"]["tensors"] if "storage" not in tensor)


@pytest.fixture(
    params=(
        "CUDA",
        pytest.param(
            "ROCm",
            marks=pytest.mark.skipif(
                sys.platform == "win32", reason="the synthetic Linux PCI sysfs names contain colons"
            ),
        ),
    )
)
def preview(monkeypatch, tmp_path, request):
    backend = request.param
    model = tmp_path / "preview.safetensors.index.json"
    weights = tmp_path / "preview-01.safetensors"
    weights.touch()
    # The source is inspected natively. A Python reopen of this manifest would fail.
    model.write_text("manifest provided by the native probe fixture")
    # One eligible card is full and another can hold the graph.
    devices = [
        {"name": f"{backend}0", "backend": backend, "free_bytes": 30 << 30},
        {"name": f"{backend}1", "backend": backend, "free_bytes": 24 << 30},
    ]
    first, second = X86_GPU, SECOND_GPU
    pci = ("0000:03:00.0", "0000:08:00.0")
    commands = linux_runtime(
        tmp_path,
        gpus=f"1, {first}, 8192, 00000000:03:00.0\n0, {second}, 16384, 00000000:08:00.0\n",
        apps=f"{second}, 4242\n",
    )
    runtime_host = RuntimeHost(
        tmp_path, affinity=tuple(range(61)), commands=commands, cuda_uuids=(first, second)
    )
    if backend == "ROCm":
        first, second = "GPU-b8dff1e274ce6c9f", "GPU-0000000000001111"
        # The cards differ in PCI function only. A wrong .0 would select the idle card.
        pci = ("0000:03:00.0", "0000:03:00.1")
        commands = linux_runtime(tmp_path, gpus="")
        commands[ROCMINFO] = ok("")
        amd_card(tmp_path)
        kfd(tmp_path, 2, 64, location=(3 << 8) | 1, unique=0x1111, gpu_id=7)
        for address, memory in zip(pci, (8, 16)):
            base = f"/sys/bus/pci/devices/{address}/mem_info_vram_"
            write(tmp_path, base + "total", f"{memory << 30}\n")
            write(tmp_path, base + "used", "0\n")
        write(tmp_path, "/sys/class/kfd/kfd/proc/4242/vram_7", "1048576\n")
        write(tmp_path, "/proc/4242/stat", "4242 (inferssd-server) S\n")
        runtime_host = RuntimeHost(
            tmp_path,
            affinity=tuple(range(61)),
            commands=commands,
            environment={"HIP_VISIBLE_DEVICES": "0,0,1"},
        )
        assert tuple(card.uuid for card in read_runtime(host=runtime_host).gpus) == (first,)
    for device, address in zip(devices, pci):
        device["pci_bus_id"] = address
    characteristics = load(X86_FILE)
    identities = characteristics["identity"]["hard"]["gpus"]
    identities[0].update(backend=backend, uuid=first)
    identities.append(dict(identities[0], uuid=second))
    characteristics["gpus"][0]["uuid"] = first
    measured = deepcopy(characteristics["gpus"][0])
    measured.update(uuid=second, index=1, name="second card", pci_bus_id=pci[1])
    for mode, rate in (("pinned", 3.3e9), ("pageable", 2.1e9)):
        for copy in measured["h2d"][mode]:
            copy["Bps"] = rate
    characteristics["gpus"].append(measured)
    facts = engine_facts(*muse_like(), path=str(weights.resolve()))
    facts["source_format"] = "safetensors"
    for tensor in facts["tensors"]:
        if ".ffn_" in tensor["name"] and "_exps.weight" in tensor["name"]:
            tensor["name"] = tensor["name"].replace("blk.", "expert.")
            tensor["storage"] = "expert"
    native_facts = {
        "model": facts,
        "cpu": "CPU",
        "devices": devices,
        "minimum_workspace_bytes": 1 << 30,
        "checkpoint_format": "BF16",
    }

    def inspect(resolution, directory, policy, *, capture_stdout):
        assert list(resolution.argv) == [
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
        assert capture_stdout and directory == tmp_path / "model-facts"
        assert policy.memory_budget_bytes == 48 << 30 and policy.runtime_seconds == 120
        assert policy.lock_path == str(tmp_path / "data" / "state" / "runtime.lock")
        assert resolution.scope == ()
        return json.dumps(native_facts)

    class Artifacts:
        strategy_host = None

        def __init__(self, inputs, *, host):
            self.native = LiveArtifacts(inputs, host=host, strategy_host=runtime_host)

        def __call__(self, fact):
            if fact.name in ("cgroup_v2", "gpu_available"):
                return Reply(True)
            if fact.name == "systemd":
                return Reply(False)
            if fact.name == "scope_memory":
                return Reply([str(48 << 30), "0"])
            if fact.name == "machine_characteristics":
                return Reply(self.machine)
            if fact.name == "model_drive_key":
                assert fact.arguments == (str(weights.resolve()),)
                return Reply(X86_DRIVE)
            assert fact.name == "runtime_facts"
            if backend == "ROCm":
                assert fact.arguments == ("ROCm", "ROCm@" + pci[0], "ROCm@" + pci[1])
            return self.native(fact)

    monkeypatch.setattr(magi2, "host_platform", lambda: "linux")
    monkeypatch.setattr(app_command, "host_platform", lambda: "linux")
    monkeypatch.setattr(magi2, "data_directory", lambda: tmp_path / "data")
    monkeypatch.setattr(magi2, "run_owned_command", inspect)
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
    return backend, model, native_facts, receipts, second, runtime_host


@pytest.mark.parametrize("preview", ("CUDA",), indirect=True)
def test_preview_rejects_unverified_model_facts(preview, tmp_path):
    _, model, found, _, _, _ = preview
    file = found["model"]["files"][0]
    found["model"]["files"].append(str(Path(file).with_name("unowned.safetensors")))
    with pytest.raises(ContractError, match="no verified tensors"):
        preview_arguments("native", model, 16, 16, 1, None, None, None, tmp_path)
    found["model"]["files"] = [Path(file).name]
    with pytest.raises(ContractError, match="absolute paths"):
        preview_arguments("native", model, 16, 16, 1, None, None, None, tmp_path)
    found["model"] = engine_facts(*muse_like(), path=file)
    with pytest.raises(ValueError, match="must describe Safetensors sources"):
        preview_arguments("native", model, 16, 16, 1, None, None, None, tmp_path)


@pytest.mark.parametrize("profile", (True, False))
def test_preview_uses_planned_device_pools_and_settings(preview, tmp_path, monkeypatch, profile):
    backend, model, found, receipts, second, _ = preview
    if not profile:
        monkeypatch.setattr(magi2, "characteristics", lambda *args: None)
    found["minimum_workspace_bytes"] = (10 << 30) - native_dense_bytes(found)
    args = preview_arguments("native", model, 16, 16, 1, None, None, None, tmp_path)
    native = dict(zip(args[::2], args[1::2]))
    assert native["--device"] == f"{backend}1"
    assert native["--encoder-vram-reserve-mib"] == "auto"
    assert receipts[-1]["device_uuid"] == second
    settings = parse((tmp_path / "preview.ssd").read_text())
    costs = dict(settings.at("place.costs").value)
    if profile:
        assert int(native["--threads"]) > 0
        assert int(native["--batch-threads"]) == 60
        assert settings.at("cpu.io_cpus").value == (60,)
        assert costs["link_gbps"] == 3.3
        assert costs["pageable_gbps"] == 2.1
        assert "second card host-to-device" in settings.at("place.costs").receipt
        assert "drive_gbps" in costs
    else:
        assert "--threads" not in native and "--batch-threads" not in native
        assert "link_gbps" not in costs and "pageable_gbps" not in costs
    assert settings.at("vram.reserve_mib").value == 1024
    # The second GPU still shows 16 GiB free, but is already working for another process.
    found["minimum_workspace_bytes"] = (31 << 29) - native_dense_bytes(found)
    rejected = preview_arguments("native", model, 16, 16, 1, None, None, None, tmp_path)
    assert dict(zip(rejected[::2], rejected[1::2]))["--device"] == "CPU"
    path = tmp_path / "input.ssd"
    path.write_text("inferssd-settings 1\nvram.reserve_mib = 512\n")
    retained = preview_arguments("native", model, 16, 16, 1, path, None, None, tmp_path)
    assert dict(zip(retained[::2], retained[1::2]))["--device"] == f"{backend}1"
    assert parse((tmp_path / "preview.ssd").read_text()).at("vram.reserve_mib").value == 512


@pytest.mark.parametrize("mask", (None, "0"))
def test_preview_reconciles_cuda_pci_when_the_ordinal_probe_fails(preview, tmp_path, mask):
    backend, model, found, receipts, second, host = preview
    if backend != "CUDA":
        pytest.skip("CUDA runtime-order probe")
    host.cuda_uuids = None
    selected = "CUDA1"
    if mask is not None:
        host.env["CUDA_VISIBLE_DEVICES"] = mask
        found["devices"] = [dict(found["devices"][1], name="CUDA0")]
        selected = "CUDA0"
    found["minimum_workspace_bytes"] = (10 << 30) - native_dense_bytes(found)
    with_pci = preview_arguments(
        "native", model, 16, 16, 1, None, selected if mask else None, None, tmp_path
    )
    assert dict(zip(with_pci[::2], with_pci[1::2]))["--device"] == selected
    assert receipts[-1]["device_uuid"] == second
    settings = parse((tmp_path / "preview.ssd").read_text())
    costs = dict(settings.at("place.costs").value)
    assert (costs["link_gbps"], costs["pageable_gbps"]) == (3.3, 2.1)
    assert settings.at("vram.reserve_mib").value == 1024
    automatic = preview_arguments("native", model, 16, 16, 1, None, None, None, tmp_path)
    assert dict(zip(automatic[::2], automatic[1::2]))["--device"] == selected

    for candidate in found["devices"]:
        del candidate["pci_bus_id"]
    unidentified = preview_arguments("native", model, 16, 16, 1, None, None, None, tmp_path)
    assert dict(zip(unidentified[::2], unidentified[1::2]))["--device"] == "CPU"
    assert receipts[-1]["device_uuid"] is None
    settings = parse((tmp_path / "preview.ssd").read_text())
    costs = dict(settings.at("place.costs").value)
    assert "link_gbps" not in costs and "pageable_gbps" not in costs
    assert settings.at("vram.reserve_mib").value == 0


@pytest.mark.parametrize("reserve_mib", (0, 4096))
def test_text_reserve_preserves_explicit_values_with_cpu_denoiser(preview, tmp_path, reserve_mib):
    _, model, _, _, _, _ = preview
    path = tmp_path / "input.ssd"
    path.write_text(f"inferssd-settings 1\nvram.reserve_mib = {reserve_mib}\n")
    args = preview_arguments("native", model, 16, 16, 1, path, "CPU", 2, tmp_path)
    native = dict(zip(args[::2], args[1::2]))
    assert native["--encoder-vram-reserve-mib"] == str(reserve_mib)
    assert parse((tmp_path / "preview.ssd").read_text()).at("vram.reserve_mib").origin == "default"


@pytest.mark.parametrize("batch_threads", (None, 5))
def test_preview_preserves_native_thread_defaults(preview, tmp_path, monkeypatch, batch_threads):
    _, model, _, _, _, _ = preview
    plan = magi2.plan

    def implied_threads(*args, **kwargs):
        return replace(plan(*args, **kwargs), threads=Threads(None, batch_threads))

    monkeypatch.setattr(magi2, "plan", implied_threads)
    args = preview_arguments("native", model, 16, 16, 1, None, None, None, tmp_path)
    native = dict(zip(args[::2], args[1::2]))
    assert "--threads" not in native
    assert native.get("--batch-threads") == (None if batch_threads is None else str(batch_threads))


def test_preview_respects_explicit_threads_and_ssd_settings(preview, tmp_path):
    backend, model, found, _, _, _ = preview
    found["minimum_workspace_bytes"] = (10 << 30) - native_dense_bytes(found)
    path = tmp_path / "input.ssd"
    path.write_text("inferssd-settings 1\nvram.budget = 0\n")
    args = preview_arguments("native", model, 16, 16, 1, path, "CPU", 2, tmp_path)
    native = dict(zip(args[::2], args[1::2]))
    assert native["--device"] == "CPU"
    assert native["--threads"] == native["--batch-threads"] == "2"
    assert parse((tmp_path / "preview.ssd").read_text()).at("vram.budget").value == 0
    with pytest.raises(ValueError, match=f"device {backend}0 cannot run this graph"):
        preview_arguments("native", model, 16, 16, 1, None, f"{backend}0", None, tmp_path)


def test_preview_rejects_more_participants_than_decode_threads(preview, tmp_path):
    _, model, _, _, _, _ = preview
    path = tmp_path / "input.ssd"
    path.write_text("inferssd-settings 1\ncpu.decode_participants = 2\n")
    with pytest.raises(ValueError, match="cpu.decode_participants exceeds the decode thread count"):
        preview_arguments("native", model, 16, 16, 1, path, "CPU", 1, tmp_path)
    assert not (tmp_path / "preview.ssd").exists()


def test_preview_rejects_inherited_swap_before_planning(preview, tmp_path, monkeypatch):
    _, model, _, receipts, _, _ = preview
    read = magi2.LiveArtifacts.__call__

    def with_swap(self, fact):
        if fact.name == "scope_memory":
            return Reply([str(48 << 30), "1048576"])
        return read(self, fact)

    monkeypatch.setattr(magi2.LiveArtifacts, "__call__", with_swap)
    monkeypatch.setattr(
        magi2, "run_owned_command", lambda *_a, **_kw: pytest.fail("unbounded native facts probe")
    )
    with pytest.raises(ValueError, match="allow no swap"):
        preview_arguments("native", model, 16, 16, 1, None, "CPU", None, tmp_path)
    assert receipts == []


@pytest.mark.parametrize("platform", ("linux", "windows", "darwin"))
def test_preview_uses_shared_owned_execution(platform, tmp_path, monkeypatch):
    monkeypatch.setattr(app_command, "host_platform", lambda: platform)
    memory = 48 << 30
    scope = (
        (
            "systemd-run",
            "--scope",
            "--quiet",
            "--unit=inferssd-pending.scope",
            "-p",
            "MemoryMax=" + str(memory),
            "-p",
            "MemorySwapMax=0",
        )
        if platform == "linux"
        else ()
    )
    policy = Policy.read(
        app_command.default_policy(tmp_path / "data" / "state", memory_bytes=memory)
    )
    planned = magi2.PreviewLaunch(("--threads", "2"), scope, policy)

    def owned(resolution, directory, policy, *, capture_stdout):
        assert not capture_stdout
        assert directory == tmp_path / "owner"
        assert resolution.argv == ("native", "--model", "model", "--threads", "2")
        assert resolution.scope == scope
        assert policy.platform == platform and policy.memory_budget_bytes == memory
        assert policy.lock_path == str(tmp_path / "data" / "state" / "runtime.lock")

    monkeypatch.setattr(magi2, "run_owned_command", owned)
    magi2.run_native(("native", "--model", "model"), planned, tmp_path / "owner")


def test_preview_keeps_dense_gpu_graph_when_experts_need_cpu(preview, tmp_path):
    backend, model, found, _, _, _ = preview
    found["devices"][1]["gpu_experts"] = False
    found["minimum_workspace_bytes"] = (10 << 30) - native_dense_bytes(found)
    args = preview_arguments("native", model, 16, 16, 1, None, None, None, tmp_path)
    native = dict(zip(args[::2], args[1::2]))
    assert native["--device"] == f"{backend}1"
    assert parse((tmp_path / "preview.ssd").read_text()).at("vram.budget").value == 0


@pytest.mark.parametrize("preview", ("CUDA",), indirect=True)
@pytest.mark.parametrize("profile", (True, False))
@pytest.mark.parametrize(
    ("platform", "backend"),
    (
        ("windows", "ROCm"),
        ("linux", "ROCm"),
        ("windows", "CUDA"),
        ("windows", "Vulkan"),
        ("linux", "Vulkan"),
    ),
)
def test_preview_measured_resident_gpu_uses_cpu_experts_without_tier_reading(
    preview, tmp_path, monkeypatch, profile, platform, backend
):
    _, model, found, receipts, _, _ = preview
    selected = f"{backend}0"
    device = dict(
        name=selected,
        backend=backend,
        free_bytes=24 << 30,
        gpu_experts=False,
        pci_bus_id="0000:03:00.0",
        resident_working_bytes=12 << 30,
    )
    found["devices"] = [device]
    # Only the measured candidate fits, not the older generic working-set estimate.
    found["minimum_workspace_bytes"] = 24 << 30
    host = (
        WindowsHost(tmp_path, FakeSystem())
        if platform == "windows"
        else RuntimeHost(tmp_path, affinity=tuple(range(8)))
    )
    assert read_runtime(host=host).gpus == ()
    artifacts = magi2.LiveArtifacts.__call__

    def missing_tier_artifacts(self, fact):
        if fact.name == "gpu_available":
            return Reply(False)
        if fact.name == "runtime_facts":
            self.native.strategy_host = host
            return self.native(fact)
        return artifacts(self, fact)

    monkeypatch.setattr(magi2.LiveArtifacts, "__call__", missing_tier_artifacts)
    monkeypatch.setattr(magi2, "host_platform", lambda: platform)
    monkeypatch.setattr(app_command, "host_platform", lambda: platform)
    fixture = (
        Path(__file__).parent / "fixtures/machine/windows-x64-igpu.json"
        if platform == "windows"
        else X86_FILE
    )
    monkeypatch.setattr(
        magi2, "characteristics", lambda *args: dumps(load(fixture)) if profile else None
    )

    path = tmp_path / "input.ssd"

    def preview_device(requested, budget="auto", reserve=0):
        path.write_text(
            f"inferssd-settings 1\nvram.budget = {budget}\nvram.reserve_mib = {reserve}\n"
        )
        args = preview_arguments("native", model, 16, 16, 1, path, requested, None, tmp_path)
        return dict(zip(args[::2], args[1::2]))

    for requested in (None, selected):
        for budget in ("auto", 0):
            native = preview_device(requested, budget)
            assert native["--device"] == selected
            assert "--dense-device-budget" not in native
            assert receipts[-1]["device_uuid"] is None
            assert ("skipped" not in receipts[-1]) == profile
            settings = parse((tmp_path / "preview.ssd").read_text(), platform=platform)
            costs = dict(settings.at("place.costs").value)
            assert "link_gbps" not in costs and "pageable_gbps" not in costs
            assert settings.at("vram.budget").value == 0
            assert settings.at("vram.reserve_mib").value == 0

    with pytest.raises(ValueError, match=f"device {selected} cannot run this graph"):
        preview_device(selected, budget=128)

    device["free_bytes"] = 16 << 30
    assert preview_device(selected, reserve=4096)["--device"] == selected
    assert preview_device(None, budget=0, reserve=4097)["--device"] == "CPU"
    with pytest.raises(ValueError, match=f"device {selected} cannot run this graph"):
        preview_device(selected, reserve=4097)

    # The documented maximum reserve leaves 8 GiB for the 12 GiB native graph.
    if backend == "Vulkan":
        assert preview_device(None, reserve=8192)["--device"] == "CPU"
    else:
        with pytest.raises(ValueError, match="typed GPU execution requires the GPUs"):
            preview_device(None, reserve=8192)
    with pytest.raises(ValueError, match=f"device {selected} cannot run this graph"):
        preview_device(selected, reserve=8192)


def test_preview_missing_tier_reading_requires_a_resident_cpu_expert_route(tmp_path):
    device = Device("ROCm0", "ROCm", 24 << 30, gpu_experts=False, resident_working_bytes=12 << 30)
    runtime = read_runtime(host=WindowsHost(tmp_path, FakeSystem()))
    for budget, candidate in (
        ("auto", replace(device, gpu_experts=True)),
        (128, device),
        (0, replace(device, resident_working_bytes=None)),
        (0, replace(device, resident_working_bytes=0)),
        (0, replace(device, resident_working_bytes=None, staged_working_bytes=6 << 30)),
        (0, replace(device, free_bytes=10 << 30, staged_working_bytes=6 << 30)),
    ):
        graph = WholeGraph("CPU", (candidate,), 12 << 30)
        assert place_graph(graph, None, runtime, None, budget, False).device == "CPU"
        with pytest.raises(ValueError, match="device ROCm0 cannot run this graph"):
            place_graph(replace(graph, requested=device.name), None, runtime, None, budget, False)


def test_preview_ambiguous_tier_reading_uses_only_native_resident_facts(tmp_path):
    device = Device(
        "CUDA0",
        "CUDA",
        24 << 30,
        pci_bus_id="0000:03:00.0",
        resident_working_bytes=12 << 30,
        staged_working_bytes=6 << 30,
    )
    second = replace(device, name="CUDA1", free_bytes=16 << 30)
    runtime = replace(
        read_runtime(host=WindowsHost(tmp_path, FakeSystem())),
        gpus=(GPUState(X86_GPU, 6 << 30, 1, pci_bus_id=device.pci_bus_id),),
        gpu_backends=("CUDA",),
    )
    for requested, selected in ((None, device), (second.name, second)):
        graph = WholeGraph("CPU", (device, second), 12 << 30, requested)
        # An explicit zero means the expert provider will not be used.
        result = place_graph(graph, None, runtime, 1024, 0, False)
        assert result.device == selected.name and result.cpu_experts
        assert result.uuid is None and result.runtime.gpus is None
        assert result.runtime.cuda_uuids == () and result.dense_device_budget_bytes is None
        assert result.reserve_mib == 1024
        if requested:
            with pytest.raises(ValueError, match="device CUDA1 cannot run this graph"):
                place_graph(graph, None, runtime, 1024, "auto", False)
        else:
            assert place_graph(graph, None, runtime, 1024, "auto", False).device == "CPU"


@pytest.mark.parametrize("preview", ("CUDA",), indirect=True)
@pytest.mark.parametrize("profile", (True, False))
def test_preview_uses_effective_cuda_room_for_staged_dense_blocks(
    preview, tmp_path, monkeypatch, profile
):
    _, model, found, receipts, second, _ = preview
    if not profile:
        monkeypatch.setattr(magi2, "characteristics", lambda *args: None)
    found["minimum_workspace_bytes"] = (18 << 30) - native_dense_bytes(found)
    busy = found["devices"][1]
    # Management reports 16 GiB free; native WDDM allocation has a lower ceiling.
    busy.update(free_bytes=11 << 30, staged_working_bytes=10 << 30, gpu_experts=False)
    args = preview_arguments("native", model, 16, 16, 1, None, None, None, tmp_path)
    native = dict(zip(args[::2], args[1::2]))
    assert native["--device"] == "CUDA1"
    assert int(native["--dense-device-budget"]) == 10 << 30
    assert receipts[-1]["device_uuid"] == second
    assert receipts[-1]["dense_device_budget_bytes"] == 10 << 30
    settings = parse((tmp_path / "preview.ssd").read_text())
    assert settings.at("vram.reserve_mib").value == 1024
    assert settings.at("vram.budget").value == 0

    busy["staged_working_bytes"] += 1
    rejected = preview_arguments("native", model, 16, 16, 1, None, None, None, tmp_path)
    assert dict(zip(rejected[::2], rejected[1::2]))["--device"] == "CPU"
    assert "--dense-device-budget" not in rejected
    with pytest.raises(ValueError, match="device CUDA1 cannot run this graph"):
        preview_arguments("native", model, 16, 16, 1, None, "CUDA1", None, tmp_path)

    reserve = tmp_path / "reserve.ssd"
    reserve.write_text("inferssd-settings 1\nvram.reserve_mib = 512\n")
    staged = preview_arguments("native", model, 16, 16, 1, reserve, "CUDA1", None, tmp_path)
    native = dict(zip(staged[::2], staged[1::2]))
    assert native["--device"] == "CUDA1"
    assert int(native["--dense-device-budget"]) == (21 << 29)
    assert parse((tmp_path / "preview.ssd").read_text()).at("vram.reserve_mib").value == 512


@pytest.mark.parametrize("preview", ("CUDA",), indirect=True)
def test_preview_prefers_full_gpu_residency_when_available(preview, tmp_path):
    _, model, found, receipts, _, _ = preview
    found["minimum_workspace_bytes"] = (7 << 30) - native_dense_bytes(found)
    resident, staged = found["devices"]
    resident["gpu_experts"] = False
    staged.update(free_bytes=6 << 30, staged_working_bytes=4 << 30)
    args = preview_arguments("native", model, 16, 16, 1, None, None, None, tmp_path)
    assert dict(zip(args[::2], args[1::2]))["--device"] == "CUDA0"
    assert "--dense-device-budget" not in args
    assert "dense_device_budget_bytes" not in receipts[-1]


@pytest.mark.parametrize("preview", ("CUDA",), indirect=True)
def test_preview_metal_staging_uses_shared_host_allowance(preview):
    _, _, _, _, _, runtime_host = preview
    metal = Device(
        "MTL0",
        "MTL",
        12 << 30,
        shared_memory=True,
        staged_working_bytes=3 << 30,
        resident_working_bytes=9 << 30,
    )
    workload = WholeGraph("CPU", (metal,), 9 << 30)
    runtime = read_runtime(host=runtime_host)

    def placement(available):
        return place_graph(
            workload, None, replace(runtime, available_bytes=available), None, "auto", False
        )

    staged = placement(4 << 30)
    assert staged.device == "MTL0" and staged.dense_device_budget_bytes == 4 << 30
    assert placement((3 << 30) - 1).device == "CPU"
    resident = placement(10 << 30)
    assert resident.device == "MTL0" and resident.dense_device_budget_bytes is None

    # The current backend reserves the actual graph before deciding which optional copies to keep.
    workload = replace(workload, devices=(replace(metal, resident_working_bytes=None),))
    for room in ((9 << 30) - 1, 9 << 30, (9 << 30) + 1):
        reserved = placement(room)
        assert reserved.device == "MTL0" and reserved.dense_device_budget_bytes == room
    assert placement((3 << 30) - 1).device == "CPU"


@pytest.mark.parametrize("preview", ("CUDA",), indirect=True)
def test_preview_private_metal_prices_the_measured_workspace(preview):
    _, _, _, _, _, runtime_host = preview
    resident_and_persistent = 12 << 30
    measured = resident_and_persistent + (192 << 20)
    metal = Device(
        "MTL0", "MTL", resident_and_persistent, shared_memory=True, resident_working_bytes=measured
    )
    workload = WholeGraph("CPU", (metal,), resident_and_persistent)
    runtime = replace(read_runtime(host=runtime_host), available_bytes=measured)

    def placement(room):
        candidates = replace(workload, devices=(replace(metal, free_bytes=room),))
        return place_graph(candidates, None, runtime, None, "auto", False)

    assert placement(resident_and_persistent).device == "CPU"
    assert placement(measured - 1).device == "CPU"
    assert placement(measured).device == "MTL0"


@pytest.mark.parametrize("preview", ("CUDA",), indirect=True)
def test_preview_uses_native_candidate_residency_at_aligned_request_boundary(preview, tmp_path):
    _, model, found, _, _, _ = preview
    available = 10263 << 20
    dense = 10674696448
    tensor, *others = (t for t in found["model"]["tensors"] if "storage" not in t)
    tensor["bytes"] = dense - sum(t["bytes"] for t in others)
    found["minimum_workspace_bytes"] = 78383104
    found["devices"][1].update(
        free_bytes=available,
        resident_working_bytes=dense + 99998504,
        staged_working_bytes=1 << 30,
    )
    reserve = tmp_path / "reserve.ssd"
    reserve.write_text("inferssd-settings 1\nvram.reserve_mib = 0\n")

    staged = preview_arguments("native", model, 16, 16, 1, reserve, "CUDA1", None, tmp_path)
    args = dict(zip(staged[::2], staged[1::2]))
    assert int(args["--dense-device-budget"]) == available

    found["devices"][1]["resident_working_bytes"] = available
    resident = preview_arguments("native", model, 16, 16, 1, reserve, "CUDA1", None, tmp_path)
    assert "--dense-device-budget" not in resident


@pytest.mark.parametrize("preview", ("CUDA",), indirect=True)
def test_preview_passes_actual_prompt_files_to_staged_admission(preview, tmp_path, monkeypatch):
    _, model, found, _, _, _ = preview
    found["minimum_workspace_bytes"] = (18 << 30) - native_dense_bytes(found)
    found["devices"][1].update(free_bytes=11 << 30, gpu_experts=False)
    encoder = tmp_path / "encoder.gguf"
    positive = tmp_path / "prompt.txt"
    negative = tmp_path / "negative.txt"
    positive.write_text("word " * 1025, encoding="utf-8")
    negative.write_text("", encoding="utf-8")

    def inspect(resolution, _directory, _policy, *, capture_stdout):
        assert capture_stdout
        assert list(resolution.argv[10:]) == [
            "--text-encoder",
            str(encoder),
            "--prompt-file",
            str(positive),
            "--negative-prompt-file",
            str(negative),
        ]
        assert len(positive.read_text(encoding="utf-8").split()) == 1025
        assert negative.read_text(encoding="utf-8") == ""
        return json.dumps(found)

    monkeypatch.setattr(magi2, "run_owned_command", inspect)
    found["devices"][1]["staged_working_bytes"] = 10 << 30

    def get_plan():
        return preview_arguments(
            "native",
            model,
            16,
            16,
            1,
            None,
            None,
            None,
            tmp_path,
            text_encoder=encoder,
            prompt_file=positive,
            negative_prompt_file=negative,
        )

    assert get_plan()[1] == "CUDA1"
    found["minimum_workspace_bytes"] += 48 << 20
    found["devices"][1]["staged_working_bytes"] += 48 << 20
    assert get_plan()[1] == "CPU"
