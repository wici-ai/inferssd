"""A model without routed experts launches as a model with them does, without a model download."""

import json
from dataclasses import replace
from functools import partial
from pathlib import Path

import pytest
from test_strategy_inputs import dense
from test_typed_launch import model_file, setup

from inferssd.configuration.settings import parse
from inferssd.launch.prepare import prepare
from inferssd.launch.typed import resolve_typed


def launch(tmp_path, platform, backends, architecture="gemma4"):
    inputs, spec, host, adapter, out = setup(tmp_path, platform, automatic=True)
    model_file(Path(spec.model), host, *dense(architecture))
    host["engine_gpu_backends"] = backends
    return replace(inputs, profile=""), spec, host, adapter, out


def with_strategy(tmp_path, platform="linux"):
    """A dense model's launch with the RTX 5090 machine's characteristics."""
    inputs, spec, host, adapter, out = launch(tmp_path, platform, ["CUDA"])
    machine = Path(__file__).parent / "fixtures/machine/linux-x86-rtx5090.json"
    host["machine_characteristics"] = machine.read_text()
    host["model_drive_key"] = None
    host["runtime_facts"] = {"cpus": list(range(61)), "gpus": [], "available_bytes": 64 << 30}
    return inputs, replace(spec, strategy=True), host, adapter, out


def resolved(inputs, spec, adapter, out, platform, memory=8 << 30):
    return prepare(
        inputs,
        resolver=partial(
            resolve_typed, spec=spec, platform=platform, directory=str(out), memory=memory
        ),
        observe=adapter,
        emit=lambda _: None,
    )


@pytest.mark.parametrize(
    "platform,backends",
    [
        ("linux", ["CUDA"]),
        ("linux", ["CUDA", "Vulkan"]),
        ("darwin", ["Metal"]),
        ("windows", ["Vulkan"]),
        ("windows", []),
    ],
)
def test_a_dense_model_takes_the_ssd_launch(tmp_path, platform, backends):
    inputs, spec, _, adapter, out = launch(tmp_path, platform, backends)
    result = resolved(inputs, spec, adapter, out, platform)
    assert result.code == 0
    argv = list(result.argv)
    # The engine maps the model and delegates GPU layer fitting to pre-load common_fit_params()
    # whenever a GPU backend is built in; CPU-only builds keep --fit off -ngl 99.
    assert "--mmap" in argv and "--no-mmap" not in argv and "--mlock" not in argv
    assert argv[argv.index("--fit") + 1] == ("on" if backends else "off")
    assert argv[argv.index("-ngl") + 1] == ("auto" if backends else "99")
    # The engine fits the context to the memory it measures.
    assert argv[argv.index("-c") + 1] == "0"
    # A pass reads none of the model's weights: no prompt in one pass.
    assert argv[argv.index("-b") + 1] == argv[argv.index("-ub") + 1] == "512"
    settings = Path(argv[argv.index("--ssd-settings") + 1])
    assert settings.name.endswith("settings.ssd") and "--ssd-telemetry" in argv
    # No routed experts: no expert source, and no mapped experts to leave unread.
    assert parse(settings.read_text(), platform=platform).at("expert.source").value == ()
    assert "--defer-experts" not in argv
    receipt = json.loads(result.outputs[-1].text)
    assert receipt["profile"] == "gemma4" and "mode" not in receipt
    assert receipt["effective"] is not None


def test_a_dense_model_needs_no_profile(tmp_path):
    inputs, spec, _, adapter, out = launch(tmp_path, "linux", ["CUDA"], architecture="qwen35")
    result = resolved(inputs, spec, adapter, out, "linux")
    assert result.code == 0
    # Without a profile the GGUF's own chat template stays.
    assert "--chat-template-file" not in result.argv
    assert json.loads(result.outputs[-1].text)["profile"] is None


def test_a_dense_model_takes_no_expert_source(tmp_path):
    inputs, spec, _, adapter, out = launch(tmp_path, "linux", ["CUDA"])
    source = tmp_path / "experts.tsv"
    source.write_text("an expert index")
    with Path(spec.settings_file).open("a") as stream:
        stream.write("expert.source=" + json.dumps([str(source)]) + "\n")
    with pytest.raises(ValueError, match="names routed experts; the model has none"):
        resolved(inputs, spec, adapter, out, "linux")


def test_a_dense_model_keeps_its_batch_sizes_with_a_strategy(tmp_path):
    inputs, spec, _, adapter, out = with_strategy(tmp_path)
    result = resolved(inputs, spec, adapter, out, "linux")
    assert result.code == 0
    argv = list(result.argv)
    # The strategy ran (its server arguments are there) and kept the batch sizes.
    assert argv[-2:] == ["--ctx-checkpoints", "1"]
    assert argv[argv.index("-b") + 1] == argv[argv.index("-ub") + 1] == "512"


@pytest.mark.parametrize(
    ("driver_order", "expected_main_gpu"),
    [
        ("reversed", "0"),  # live driver order (B, A): roomier card B is ordinal 0
        ("unavailable", "1"),  # cuda_uuids=None falls back to profile order (A, B): B is ordinal 1
    ],
)
def test_dense_launch_queries_live_cuda_order(tmp_path, driver_order, expected_main_gpu):
    inputs, spec, host, adapter, out = with_strategy(tmp_path)
    machine = json.loads(host["machine_characteristics"])
    card_a = machine["gpus"][0]["uuid"]
    card_b = "GPU-00000000-0000-4000-8000-000000000017"
    machine["gpus"].append({**machine["gpus"][0], "index": 1, "uuid": card_b})
    host["machine_characteristics"] = json.dumps(machine)

    observed_backends = []

    def live_observe(query):
        if query.name == "runtime_facts":
            observed_backends.append(query.arguments)
            facts = {
                "cpus": list(range(61)),
                "gpus": [
                    {"uuid": card_a, "backend": "CUDA", "free_bytes": 512 << 20, "processes": 0},
                    {"uuid": card_b, "backend": "CUDA", "free_bytes": 8 << 30, "processes": 0},
                ],
                "available_bytes": 64 << 30,
            }
            # Mirror live.py: only populate native cuda_uuids when CUDA was requested.
            if driver_order == "reversed" and "CUDA" in query.arguments:
                facts["cuda_uuids"] = [card_b, card_a]
            host["runtime_facts"] = facts
        return adapter(query)

    result = resolved(inputs, spec, live_observe, out, "linux")
    assert result.code == 0
    assert ("CUDA",) in observed_backends
    argv = list(result.argv)
    assert argv[argv.index("--split-mode") + 1] == "none"
    assert argv[argv.index("--main-gpu") + 1] == expected_main_gpu


def test_dense_launch_omits_cuda_placement_when_driver_order_unreadable(tmp_path):
    inputs, spec, host, adapter, out = with_strategy(tmp_path)
    machine = json.loads(host["machine_characteristics"])
    card_a = machine["gpus"][0]["uuid"]
    card_b = "GPU-00000000-0000-4000-8000-000000000017"
    machine["gpus"].append({**machine["gpus"][0], "index": 1, "uuid": card_b})
    host["machine_characteristics"] = json.dumps(machine)
    host["runtime_facts"] = {
        "cpus": list(range(61)),
        "gpus": [
            {"uuid": card_a, "backend": "CUDA", "free_bytes": 512 << 20, "processes": 0},
            {"uuid": card_b, "backend": "CUDA", "free_bytes": 8 << 30, "processes": 0},
        ],
        "available_bytes": 64 << 30,
        "cuda_uuids": [],
    }
    result = resolved(inputs, spec, adapter, out, "linux")
    assert result.code == 0
    assert "--main-gpu" not in result.argv and "--split-mode" not in result.argv


def _muse_glimmer_probe(rows, draft=2.5, *, homes=None):
    data = {
        "version": 1,
        "steps": 8,
        "rows": [
            {"rows": index + 1, "ms": ms, "sink_ms": 0.0, "dense_ms": ms}
            for index, ms in enumerate(rows)
        ],
        "draft": {"ms": draft, "sink_ms": 0.0, "dense_ms": draft},
    }
    if homes is not None:
        data["homes"] = homes
    return data


def _muse_glimmer_setup(
    tmp_path,
    *,
    machine_file="linux-x86-rtx5090.json",
    platform="linux",
    backends=("CUDA",),
    free_vram_gib=30,
    available_gib=64,
    memory_gib=64,
    companion_gib=2,
    measured=None,
    subdir=None,
):
    from test_qwen4_dspark import companion_recorded

    inputs, spec, host, adapter, out = setup(tmp_path, platform, automatic=True)
    model_dir = tmp_path / "muse-glimmer-1.5"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
    model_path.write_bytes(b"GGUF")
    draft_dir = model_dir / subdir if subdir else model_dir
    draft_dir.mkdir(parents=True, exist_ok=True)
    draft_path = draft_dir / "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
    draft_path.write_bytes(b"GGUF")

    gib = 1 << 30
    target_facts = {
        "paths": [str(model_path)],
        "architecture": "muse-glimmer",
        "dense_bytes": 15 * gib,
        "dense_read_bytes": 14 * gib,
        "layer_format_bytes": [["Q4_K", 14 * gib]],
        "cuda_layer_bytes": [256 << 20] * 52 + [768 << 20],  # 13.75 GiB GPU weights
        "experts": None,
    }
    host["model_facts"] = target_facts
    host["draft_model_facts"] = {
        str(draft_path): companion_recorded(
            str(draft_path),
            kind="draft-dflash2",
            block_size=16,
            dense_bytes=companion_gib * gib,
            lookup_bytes=0,
        )
    }
    host["engine_gpu_backends"] = list(backends)
    machine_data = json.loads(
        (Path(__file__).parent / "fixtures/machine" / machine_file).read_text()
    )
    host["machine_characteristics"] = json.dumps(machine_data)
    host["model_drive_key"] = (
        machine_data["storage"][0]["drive_key"] if machine_data["storage"] else None
    )
    gpus = []
    if free_vram_gib is not None and machine_data["gpus"]:
        gpus = [
            {
                "uuid": machine_data["gpus"][0]["uuid"],
                "backend": "CUDA",
                "free_bytes": int(free_vram_gib * gib),
                "processes": 0,
            }
        ]
    host["runtime_facts"] = {
        "cpus": [row["id"] for row in machine_data["cpu"]["logical"]],
        "gpus": gpus,
        "available_bytes": int(available_gib * gib),
    }
    if measured is not None:
        host["decode_probe"] = {str(draft_path): measured}
    spec = replace(spec, model=str(model_path), settings_file=None, strategy=True)
    return replace(inputs, profile=""), spec, host, adapter, out, str(draft_path), memory_gib * gib


def test_muse_glimmer_auto_discovers_and_admits_dflash2_drafter(tmp_path):
    rows = [11.5] + [12.0 + 0.35 * i for i in range(15)]
    inputs, spec, _, adapter, out, draft_path, mem = _muse_glimmer_setup(
        tmp_path,
        free_vram_gib=30,
        measured=_muse_glimmer_probe(rows, draft=2.5),
    )
    result = resolved(inputs, spec, adapter, out, "linux", memory=mem)
    assert result.code == 0
    argv = list(result.argv)
    start = argv.index("--spec-type")
    assert argv[start : start + 6] == [
        "--spec-type",
        "draft-dflash2",
        "--spec-draft-model",
        draft_path,
        "--spec-draft-n-max",
        "15",
    ]
    assert "--defer-experts" not in argv
    settings = Path(argv[argv.index("--ssd-settings") + 1])
    assert parse(settings.read_text(), platform="linux").at("expert.source").value == ()
    receipt = json.loads(result.outputs[-1].text)
    assert receipt["profile"] is None
    notes = receipt["strategy"]["notes"]
    assert any(
        "draft head: loaded;" in note and "dense model (no routed experts)" in note
        for note in notes
    )
    assert not any("routed experts homed natively on GPU" in note for note in notes)


def test_muse_glimmer_rejects_drafter_that_breaks_full_discrete_gpu_residency(tmp_path):
    # Target GPU footprint is 13.75 GiB; with a 2 GiB drafter it is 15.75 GiB.
    # On 15.0 GiB free VRAM, plain fits resident while loaded spills -> must reject.
    rows = [11.5] + [12.0 + 0.35 * i for i in range(15)]
    inputs, spec, _, adapter, out, draft_path, mem = _muse_glimmer_setup(
        tmp_path / "tight",
        free_vram_gib=15.0,
        measured=_muse_glimmer_probe(rows, draft=2.5),
    )
    result = resolved(inputs, spec, adapter, out, "linux", memory=mem)
    assert result.code == 0
    assert "--spec-type" not in result.argv and draft_path not in result.argv
    notes = json.loads(result.outputs[-1].text)["strategy"]["notes"]
    assert any("breaks full GPU residency of the dense target model" in n for n in notes)

    # On 10.0 GiB free VRAM, plain already exceeds VRAM (13.75 > 10.0) -> guard does not
    # reject; the empirical decode probe decides.
    inputs2, spec2, _, adapter2, out2, draft_path2, mem2 = _muse_glimmer_setup(
        tmp_path / "already-spilled",
        free_vram_gib=10.0,
        measured=_muse_glimmer_probe(rows, draft=2.5),
    )
    result2 = resolved(inputs2, spec2, adapter2, out2, "linux", memory=mem2)
    assert result2.code == 0
    assert draft_path2 in result2.argv


def test_muse_glimmer_rejects_drafter_breaking_unified_residency_or_homes_status(tmp_path):
    rows = [11.5] + [12.0 + 0.35 * i for i in range(15)]
    # Unified memory (GB10, 4 GiB headroom): 19 GiB available -> 15 GiB room:
    # plain 13.75 GiB fits while loaded 15.75 GiB exceeds unified memory -> reject.
    inputs, spec, _, adapter, out, draft_path, mem = _muse_glimmer_setup(
        tmp_path / "uma-tight",
        machine_file="linux-arm-gb10.json",
        free_vram_gib=19.0,
        available_gib=19.0,
        memory_gib=19,
        measured=_muse_glimmer_probe(rows, draft=2.5),
    )
    result = resolved(inputs, spec, adapter, out, "linux", memory=mem)
    assert result.code == 0
    assert "--spec-type" not in result.argv and draft_path not in result.argv
    notes = json.loads(result.outputs[-1].text)["strategy"]["notes"]
    assert any("unified memory" in n and "breaks full GPU residency" in n for n in notes)

    # Probe-reported homes status showing eviction when plain target fits -> reject.
    inputs2, spec2, _, adapter2, out2, draft_path2, mem2 = _muse_glimmer_setup(
        tmp_path / "homes-evicted",
        free_vram_gib=30.0,
        measured=_muse_glimmer_probe(
            rows,
            draft=2.5,
            homes={"held": 48, "target": 52, "total": 52, "plain_target_fits": True},
        ),
    )
    result2 = resolved(inputs2, spec2, adapter2, out2, "linux", memory=mem2)
    assert result2.code == 0
    assert "--spec-type" not in result2.argv and draft_path2 not in result2.argv
    notes2 = json.loads(result2.outputs[-1].text)["strategy"]["notes"]
    assert any(
        "breaks full GPU residency of the dense target model (48/52 held)" in n for n in notes2
    )


def test_muse_glimmer_draft_model_off_suppresses_auto_discovery(tmp_path):
    rows = [11.5] + [12.0 + 0.35 * i for i in range(15)]
    inputs, spec, _, adapter, out, draft_path, mem = _muse_glimmer_setup(
        tmp_path,
        free_vram_gib=30,
        measured=_muse_glimmer_probe(rows, draft=2.5),
    )
    result = resolved(inputs, replace(spec, draft_model="off"), adapter, out, "linux", memory=mem)
    assert result.code == 0
    assert draft_path not in result.argv
    assert list(result.argv[-2:]) == ["--spec-type", "none"]
