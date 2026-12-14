"""Keep the launcher's profile selection in sync with native SSD text decoders."""

import json
import re
from dataclasses import replace
from pathlib import Path

import pytest
from test_strategy_inputs import dense, engine_facts
from test_typed_launch import model_file, qwen_like, resolve, setup

from inferssd.contracts import ContractError
from inferssd.engine.model import validate
from inferssd.launch.typed import PROFILES, SSD_ARCHITECTURES
from inferssd.machine.command import launch_refusal
from inferssd.strategy.inputs import facts_from_engine, model_facts_from, model_facts_json
from inferssd.strategy.kernels import gpu_expert_refusal


def native_decoders():
    src = Path(__file__).resolve().parents[2] / "engine/src"
    arch = (src / "llama-arch.cpp").read_text(encoding="utf-8")
    names = dict(re.findall(r'\{\s*(LLM_ARCH_\w+),\s*"([^"]+)"', arch))
    adapter = (src / "ssd/model-adapter.cpp").read_text(encoding="utf-8")

    def cases(source, function):
        body = source.split(function, 1)[1].split("default:", 1)[0]
        return set(re.findall(r"case (LLM_ARCH_\w+):", body))

    routed = cases(adapter, "expert_requirements describe_experts(")
    diffusion = cases(arch, "bool llm_arch_is_diffusion(")
    return {names[key] for key in routed - diffusion}


def test_profiles_cover_native_ssd_decoders():
    assert set(SSD_ARCHITECTURES) == native_decoders()
    assert set(PROFILES) == set(SSD_ARCHITECTURES.values())
    assert list(PROFILES)[:7] == [
        "dsv",
        "muse",
        "kimi-k3",
        "qwen4exp",
        "qwen35moe",
        "gemma4",
        "minimax-m3",
    ]


def ungated_facts(arch, path):
    # Match the absent gate in engine/tests/ssd/test-model-facts.cpp.
    raw = engine_facts(*qwen_like("toy"), path=path)
    raw["architecture"] = arch
    raw["metadata"] = {"general.architecture": arch, f"{arch}.expert_used_count": 2}
    raw["tensors"] = [t for t in raw["tensors"] if ".ffn_gate_exps." not in t["name"]]
    layout = raw["experts"]
    (fmt,) = layout["formats"]
    layout["expert_bytes"] -= fmt["gate"]["bytes"]
    layout["expert_read_bytes"] -= layout["read_bytes"]["gate"]
    fmt["gate"] = {"type": "none", "bytes": 0}
    layout["read_bytes"]["gate"] = 0
    return raw


@pytest.mark.parametrize("arch", sorted(native_decoders() - {"deepseek41", "muse-spark"}))
def test_routed_decoder_uses_gguf_defaults(tmp_path, arch):
    inputs, spec, host, adapter, out = setup(tmp_path, automatic=True)
    # Exercise the launcher after the engine has admitted the layout, not native loading.
    ungated = arch in ("ergo", "nemotron_h_moe")
    raw = (
        validate(ungated_facts(arch, spec.model))
        if ungated
        else engine_facts(*qwen_like(arch), path=spec.model)
    )
    facts = facts_from_engine(raw)
    host["model_facts"] = model_facts_json(facts)
    assert model_facts_from(host["model_facts"]) == facts
    if ungated:
        assert [r.name for r in facts.experts.roles] == ["up", "down"]
        assert facts.experts.routed_bytes == sum(
            t["bytes"] for t in raw["tensors"] if "_exps.weight" in t["name"]
        )
        assert gpu_expert_refusal(facts.experts) is None
    assert launch_refusal(raw) is None
    result = resolve(replace(inputs, profile=""), spec, adapter, out)
    assert json.loads(result.outputs[-1].text)["profile"] == arch
    assert "--defer-experts" in result.argv
    assert "--chat-template-file" not in result.argv
    assert "--temp" not in result.argv


def test_dense_llama_keeps_the_ordinary_graph(tmp_path):
    inputs, spec, host, adapter, out = setup(tmp_path, automatic=True)
    model_file(Path(spec.model), host, *dense("llama"))
    result = resolve(replace(inputs, profile=""), spec, adapter, out)
    assert json.loads(result.outputs[-1].text)["profile"] is None
    assert "--defer-experts" not in result.argv


def test_missing_gate_is_only_valid_for_ungated_layouts():
    raw = ungated_facts("qwen3moe", "model.gguf")
    with pytest.raises(ContractError, match="gate"):
        validate(raw)
    raw["architecture"] = "ergo"
    raw["experts"]["formats"][0]["gate"]["type"] = "q8_0"
    with pytest.raises(ContractError, match="gate"):
        validate(raw)


def test_ungated_record_checks_architecture_and_layer_formats():
    raw = validate(ungated_facts("ergo", "model.gguf"))
    record = model_facts_json(facts_from_engine(raw))
    with pytest.raises(ContractError, match="gate"):
        model_facts_from({**record, "architecture": "qwen3moe"})
    record["experts"]["layer_formats"] = [{"up": "Q8_0", "gate": "Q8_0", "down": "Q8_0"}]
    with pytest.raises(ContractError, match="gate"):
        model_facts_from(record)
    record["experts"]["layer_formats"][0]["gate"] = "NONE"
    assert gpu_expert_refusal(model_facts_from(record).experts) is None
