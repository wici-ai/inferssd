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
    [("linux", ["CUDA"]), ("darwin", ["Metal"]), ("windows", ["Vulkan"]), ("windows", [])],
)
def test_a_dense_model_takes_the_ssd_launch(tmp_path, platform, backends):
    inputs, spec, _, adapter, out = launch(tmp_path, platform, backends)
    result = resolved(inputs, spec, adapter, out, platform)
    assert result.code == 0
    argv = list(result.argv)
    # The engine maps the model and puts its layers on the GPU; nothing locks or copies it.
    assert "--mmap" in argv and "--no-mmap" not in argv and "--mlock" not in argv
    assert argv[argv.index("-ngl") + 1] == "99"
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
