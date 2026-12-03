"""Typed preparation/ownership contracts; synthetic metadata is not GPU evidence."""

import argparse
import json
import os
import re
import sys
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

import pytest
from test_engine_runtime import Effects, Owner, policy
from test_strategy_inputs import (
    F32,
    Q8_0,
    deepseek_like,
    engine_facts,
    moe,
    muse_like,
    recorded_facts,
)

from inferssd.configuration.settings import parse
from inferssd.engine import runtime
from inferssd.launch import typed_command
from inferssd.launch.prepare import prepare
from inferssd.launch.recorded import RecordedArtifacts
from inferssd.launch.typed import LaunchSpec, reject_legacy_environment, resolve_typed
from inferssd.launch.typed_command import main
from inferssd.launch.types import LaunchInput, Threads


def model_file(path, host, tensors, kv):
    """PATH, a model file whose facts, the engine's of TENSORS and KV, HOST records."""
    path.write_bytes(b"GGUF")
    host["model_facts"] = recorded_facts(tensors, kv, path=str(path))
    return str(path)


def setup(tmp_path, platform="linux", automatic=False):
    root = tmp_path / "repo"
    template = root / "engine/models/templates/muse-spark.jinja"
    template.parent.mkdir(parents=True)
    template.write_text("template")
    binary = root / "bin/server"
    binary.parent.mkdir()
    binary.write_text("must never execute")
    binary.chmod(0o755)
    settings = root / "input.ssd"
    source = root / "provided.tsv"
    source.write_text("explicit source fixture; resolver does not validate payloads")
    text = "inferssd-settings 1\nprefetch.depth=4 # measured predictor depth\n"
    if not automatic:
        text += "expert.source=" + json.dumps([str(source)]) + " # provided index\n"
    settings.write_text(text)
    host = {
        "platform_system": {"linux": "Linux", "darwin": "Darwin", "windows": "Windows"}[platform],
        "platform_machine": "arm64",
        "euid": 0,
        "cgroup_v2": True,
        "gpu_available": True,
        "gpu_processes": "",
        "engine_gpu_backends": ["Metal"] if platform == "darwin" else ["CUDA"],
    }
    tensors = [(f"blk.0.ffn_{r}_exps.weight", (32, 32, 256), Q8_0) for r in ("up", "gate", "down")]
    tensors.append(("blk.0.attn_norm.weight", (32,), F32))
    model = model_file(root / "model.gguf", host, tensors, {"general.architecture": "muse-spark"})
    spec = LaunchSpec(model, 8080, str(settings), (("prefetch.depth", "2"),), str(binary))
    inputs = LaunchInput(str(root), (("PATH", "/bin"), ("PRIVATE_TOKEN", "never-persist")))
    out = tmp_path / "run"
    out.mkdir()
    adapter = RecordedArtifacts(inputs, host)
    return inputs, spec, host, adapter, out


def session(variables, home):
    """VARIABLES as this process's whole environment, for a user whose home is HOME.

    POSIX finds the home directory without the environment; Windows reads USERPROFILE.
    """
    return {**dict(variables), "USERPROFILE": str(home)}


def resolve(inputs, spec, adapter, out, platform="linux", configured=None):
    return prepare(
        inputs,
        resolver=partial(
            resolve_typed,
            spec=spec,
            platform=platform,
            directory=str(out),
            memory=4 << 30,
            configured=configured,
        ),
        observe=adapter,
        emit=lambda _: None,
    )


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_settings_file_and_cli_provenance_reach_native_argv(tmp_path, platform):
    inputs, spec, _, adapter, out = setup(tmp_path, platform)
    result = resolve(inputs, spec, adapter, out, platform)
    assert result.code == 0 and not result.assigned_environment
    assert "--ssd-settings" in result.argv and "--ssd-telemetry" in result.argv
    assert result.argv[result.argv.index("--ssd-prefetch-depth") + 1] == "2"
    assert not {"-t", "-tb", "-C", "-Cb"} & set(result.argv)  # unset counts keep server defaults
    body = (out / "settings.ssd").read_text()
    assert "expert.source" in body and "provided index" in body
    assert "prefetch.depth" not in body  # actual CLI wins, registry defaults stay defaults
    native = parse(body, str(out / "settings.ssd"), overrides=spec.overrides, platform=platform)
    assert native.at("prefetch.depth").origin == "cli"
    assert native.at("vram.budget").origin == "default"
    assert native.at("expert.source").origin == "file"
    assert not any("GGML_KIMI" in x for x in result.argv)
    assert ("MemoryMax=4294967296" in result.scope) == (platform == "linux")
    # Every platform's SSD executor reads the routed experts; none stay with the model.
    assert "--defer-experts" in result.argv and "--cpu-moe" not in result.argv
    assert not (out / "native-events.jsonl").exists()  # only the native writer owns creation
    with pytest.raises(FileExistsError):
        resolve(inputs, spec, adapter, out, platform)


@pytest.mark.parametrize("platform", ["linux", "darwin", "windows"])
@pytest.mark.parametrize("projector", [False, True, "split"])
def test_large_engine_tensor_facts_request_native_ssd_planning(tmp_path, platform, projector):
    inputs, spec, host, adapter, out = setup(tmp_path, platform, automatic=True)
    inputs = replace(inputs, profile="")
    model = Path(spec.model)
    # The placeholder file is deliberately tiny. The planner must budget from
    # the engine's own fact for the model and all of its resolved tensors.
    model_file(
        model,
        host,
        [("blk.0.attn_q.weight", (4096, 4096, 5 if projector else 7), F32)],
        {"general.architecture": "ergo"},
    )
    host["available_memory"] = 640 << 20
    if projector:
        mmproj = model.with_name(
            "mmproj-00002-of-00002.gguf" if projector == "split" else "mmproj.gguf"
        )
        mmproj.write_bytes(b"GGUF")
        files = [str(mmproj)]
        if projector == "split":
            files.insert(0, str(model.with_name("mmproj-00001-of-00002.gguf")))
        host["model_facts"]["projector"] = {"files": files, "tensor_bytes": 80 << 20}
        spec = replace(spec, mmproj=str(mmproj))

    result = resolve(inputs, spec, adapter, out, platform)

    assert result.argv[0] == spec.binary
    budget = result.argv.index("--ssd-weight-auto-host-bytes")
    assert result.argv[budget + 1] == str(4 << 30)
    assert "--ssd-weight-budget-mib" not in result.argv
    assert result.argv[result.argv.index("--fit") + 1] == "on"
    receipt = json.loads(result.outputs[-1].text)["ssd_weights"]
    assert receipt == {"mode": "auto", "host_cap_bytes": 4 << 30}
    if projector:
        assert result.argv[result.argv.index("--mmproj") + 1] == spec.mmproj


@pytest.mark.parametrize("platform", ["linux", "darwin", "windows"])
@pytest.mark.parametrize("host_mib, context", [(640, None), (1024, None), (640, 2736)])
def test_context_is_fitted_only_when_unset(tmp_path, platform, host_mib, context):
    inputs, spec, host, adapter, out = setup(tmp_path, platform, automatic=True)
    model_file(
        Path(spec.model),
        host,
        [("blk.0.attn_q.weight", (4096, 4096, 7), F32)],
        {"general.architecture": "llama"},
    )
    host["available_memory"] = host_mib << 20

    argv = resolve(
        replace(inputs, profile=None), replace(spec, context=context), adapter, out, platform
    ).argv

    assert argv[argv.index("--fit") + 1] == "on"
    if context is None:
        assert "-c" not in argv
    else:
        assert argv[argv.index("-c") + 1] == str(context)


@pytest.mark.parametrize("platform", ["linux", "darwin", "windows"])
@pytest.mark.parametrize("architecture", ["muse-spark", "qwen3next", "deepseek32"])
def test_weight_pressure_and_expert_selection_are_delegated_to_native(
    tmp_path, platform, architecture
):
    inputs, spec, host, adapter, out = setup(tmp_path, platform, automatic=True)
    if architecture == "muse-spark":
        template = tmp_path / "repo/engine/models/templates/muse-spark.jinja"
        spec = replace(spec, template=str(template))
    else:
        inputs = replace(inputs, profile=None)
    model_file(
        Path(spec.model),
        host,
        [("blk.0.attn_q.weight", (4096, 4096, 7), F32)]
        + [(f"blk.0.ffn_{r}_exps.weight", (4096, 4096, 32), Q8_0) for r in ("up", "gate", "down")],
        {"general.architecture": architecture},
    )
    host["available_memory"] = 640 << 20

    result = resolve(inputs, spec, adapter, out, platform)

    assert result.argv[result.argv.index("--ssd-weight-auto-host-bytes") + 1] == str(4 << 30)
    assert "--ssd-weight-budget-mib" not in result.argv
    assert "--defer-experts" not in result.argv
    assert result.argv[result.argv.index("--fit") + 1] == "on"
    receipt = json.loads(result.outputs[-1].text)
    assert receipt["effective"]["values"]["expert.source"] == []


def test_small_qwen3next_keeps_native_expert_auto_selection(tmp_path):
    inputs, spec, host, adapter, out = setup(tmp_path, "darwin", automatic=True)
    model_file(
        Path(spec.model),
        host,
        [("blk.0.attn_norm.weight", (256,), F32)]
        + [(f"blk.0.ffn_{r}_exps.weight", (256, 256, 4), Q8_0) for r in ("up", "gate", "down")],
        {"general.architecture": "qwen3next"},
    )
    host["available_memory"] = 640 << 20

    result = resolve(replace(inputs, profile=None), spec, adapter, out, "darwin")

    assert "--defer-experts" not in result.argv
    assert json.loads(result.outputs[-1].text)["effective"]["values"]["expert.source"] == []


@pytest.mark.parametrize("platform", ["linux", "darwin", "windows"])
@pytest.mark.parametrize("grouped_executor", [True, False, None])
@pytest.mark.parametrize("host_mib", [640, 2048])
def test_grouped_expert_selection_is_native(tmp_path, platform, grouped_executor, host_mib):
    inputs, spec, host, adapter, out = setup(tmp_path, platform, automatic=True)
    model_file(
        Path(spec.model),
        host,
        [("blk.0.attn_norm.weight", (4096,), F32)]
        + [(f"blk.0.ffn_{r}_exps.weight", (4096, 4096, 32), Q8_0) for r in ("up", "gate", "down")],
        {"general.architecture": "deepseek32"},
    )
    if grouped_executor is not None:
        host["model_facts"]["experts"]["grouped_executor"] = grouped_executor
    host["available_memory"] = host_mib << 20

    result = resolve(replace(inputs, profile=None), spec, adapter, out, platform)

    assert "--defer-experts" not in result.argv
    assert result.argv[result.argv.index("--ssd-weight-auto-host-bytes") + 1] == str(4 << 30)
    receipt = json.loads(result.outputs[-1].text)
    assert receipt["effective"]["values"]["expert.source"] == []


@pytest.mark.parametrize("platform", ["linux", "darwin", "windows"])
def test_ungated_experts_use_only_two_projections(tmp_path, platform):
    from inferssd.strategy.inputs import facts_from_engine, model_facts_from, model_facts_json

    inputs, spec, host, adapter, out = setup(tmp_path, platform, automatic=True)
    Path(spec.model).write_bytes(b"GGUF")
    facts = engine_facts(
        [
            ("blk.0.attn_norm.weight", (4096,), F32),
            ("blk.0.ffn_up_exps.weight", (4096, 4096, 32), Q8_0),
            ("blk.0.ffn_down_exps.weight", (4096, 4096, 32), Q8_0),
        ],
        {"general.architecture": "ergo"},
        path=spec.model,
    )
    size = facts["tensors"][1]["bytes"] // 32
    role = {"type": "q8_0", "bytes": size}
    facts["experts"] = {
        "count": 32,
        "used": 2,
        "latent": 4096,
        "hidden": 4096,
        "layers": [[0, 0]],
        "formats": [{"up": role, "gate": {"type": "none", "bytes": 0}, "down": role}],
        "read_bytes": {"up": size, "gate": 0, "down": size},
        "expert_bytes": 2 * size,
        "expert_read_bytes": 2 * size,
        "grouped_executor": True,
    }
    model = facts_from_engine(facts)
    host["model_facts"] = model_facts_json(model)
    host["available_memory"] = 640 << 20
    result = resolve(replace(inputs, profile=None), spec, adapter, out, platform)
    assert "--defer-experts" not in result.argv
    assert json.loads(result.outputs[-1].text)["effective"]["values"]["expert.source"] == []
    assert model_facts_from(model_facts_json(model)) == model
    assert [role.name for role in model.experts.roles] == ["up", "down"]


@pytest.mark.parametrize("platform", ["linux", "darwin", "windows"])
@pytest.mark.parametrize(
    "disabled,explicit", [(True, None), (True, []), (False, []), (False, ["model"])]
)
def test_native_expert_fit_respects_explicit_sources(tmp_path, platform, disabled, explicit):
    inputs, spec, host, adapter, out = setup(tmp_path, platform, automatic=True)
    model_file(
        Path(spec.model),
        host,
        [("blk.0.attn_norm.weight", (256,), F32)]
        + [(f"blk.0.ffn_{r}_exps.weight", (256, 256, 4), Q8_0) for r in ("up", "gate", "down")],
        {"general.architecture": "qwen3next"},
    )
    host["model_facts"]["experts"]["grouped_executor"] = True
    host["available_memory"] = 2048 << 20
    if explicit is not None:
        overrides = (
            *spec.overrides,
            ("expert.source", json.dumps([spec.model] if explicit else [])),
        )
        spec = replace(spec, overrides=overrides)

    argv = resolve(
        replace(inputs, profile=None),
        replace(spec, no_ssd_experts=disabled),
        adapter,
        out,
        platform,
    ).argv

    assert "--no-ssd-experts" not in argv
    expected = json.dumps([spec.model] if explicit else [], ensure_ascii=False)
    assert argv[argv.index("--ssd-expert-source") + 1] == expected
    assert ("--defer-experts" in argv) is bool(explicit)


@pytest.mark.parametrize("declaration", ["cli", "file", "configured"])
def test_no_ssd_experts_rejects_an_effective_nonempty_source(tmp_path, declaration):
    inputs, spec, _, adapter, out = setup(tmp_path, automatic=declaration == "cli")
    spec = replace(spec, no_ssd_experts=True)
    if declaration == "cli":
        spec = replace(spec, overrides=(*spec.overrides, ("expert.source", '["experts.gguf"]')))
    configured = (
        parse(Path(spec.settings_file).read_text(), spec.settings_file)
        if declaration == "configured"
        else None
    )
    with pytest.raises(
        ValueError, match="--no-ssd-experts conflicts with a nonempty expert.source"
    ):
        resolve(inputs, spec, adapter, out, configured=configured)

    cleared = (*spec.overrides, ("expert.source", "[]"))
    if configured is not None:
        configured = parse(
            Path(spec.settings_file).read_text(), spec.settings_file, overrides=cleared
        )
    argv = resolve(
        inputs, replace(spec, overrides=cleared), adapter, out, configured=configured
    ).argv
    assert argv[argv.index("--ssd-expert-source") + 1] == "[]"
    assert "--defer-experts" not in argv


def test_no_ssd_experts_preserves_an_empty_source_from_settings(tmp_path):
    inputs, spec, _, adapter, out = setup(tmp_path, automatic=True)
    Path(spec.settings_file).write_text("inferssd-settings 1\nexpert.source = []\n")
    argv = resolve(inputs, replace(spec, no_ssd_experts=True), adapter, out).argv
    assert "--ssd-expert-source" not in argv and "--no-ssd-experts" not in argv
    effective = parse((out / "settings.ssd").read_text()).at("expert.source")
    assert effective.origin == "file" and effective.value == ()


@pytest.mark.parametrize("platform", ["linux", "darwin", "windows"])
@pytest.mark.parametrize("cap", [2, 385, 1024])
def test_explicit_cap_reaches_native_admission_without_a_host_estimate(tmp_path, platform, cap):
    inputs, spec, host, adapter, out = setup(tmp_path, platform, automatic=True)
    spec = replace(
        spec, template=str(Path(inputs.repo) / "engine/models/templates/muse-spark.jinja")
    )
    host["available_memory"] = 640 << 20
    result = resolve(inputs, replace(spec, weight_budget_mib=cap), adapter, out, platform)
    assert result.argv[result.argv.index("--ssd-weight-budget-mib") + 1] == str(cap)
    assert "--ssd-weight-auto-host-bytes" not in result.argv
    assert "available_memory" not in {fact.name for fact in result.observations}
    assert json.loads(result.outputs[-1].text)["ssd_weights"] == {
        "mode": "explicit",
        "budget_mib": cap,
    }


def test_numbered_hub_shard_alias_reaches_native_loader(tmp_path):
    inputs, spec, host, adapter, out = setup(tmp_path, "darwin", automatic=True)
    original = Path(spec.model)
    alias = original.with_name("model-00001-of-00002.gguf")
    try:
        alias.symlink_to(original)
    except OSError as error:
        if getattr(error, "winerror", None) != 1314:
            raise
        pytest.skip("this Windows user cannot create symbolic links")
    host["model_facts"]["paths"] = [str(alias)]

    result = resolve(inputs, replace(spec, model=str(alias)), adapter, out, "darwin")

    assert result.argv[result.argv.index("-m") + 1] == str(alias)


@pytest.mark.parametrize(
    "platform,present,chosen",
    [
        ("linux", ["build", "build-linux-cpu", "build-linux-cuda"], "build-linux-cuda"),
        ("linux", ["build", "build-linux-cpu"], "build-linux-cpu"),
        ("linux", ["build", "build-mac"], "build"),
        ("darwin", ["build", "build-mac", "build-macos-metal"], "build-macos-metal"),
        ("darwin", ["build", "build-mac"], "build-mac"),
        ("darwin", ["build", "build-linux-cpu"], "build"),
    ],
)
def test_repo_adapter_prefers_preset_build_directories(tmp_path, platform, present, chosen):
    inputs, spec, _, adapter, out = setup(tmp_path, platform)
    for name in present:
        binary = Path(inputs.repo) / name / "bin/inferssd-server"
        binary.parent.mkdir(parents=True)
        binary.write_text("must never execute")
        binary.chmod(0o755)
    result = resolve(inputs, replace(spec, binary=None), adapter, out, platform)
    assert result.code == 0
    assert str((Path(inputs.repo) / chosen / "bin/inferssd-server").resolve()) in result.argv


@pytest.mark.parametrize(
    "platform,first", [("linux", "build-linux-cuda"), ("darwin", "build-macos-metal")]
)
def test_repo_adapter_reports_the_preset_build_when_none_exists(tmp_path, platform, first):
    inputs, spec, _, adapter, out = setup(tmp_path, platform)
    missing = "missing server executable: .*" + re.escape(
        os.sep + os.path.join(first, "bin", "inferssd-server")
    )
    with pytest.raises(ValueError, match=missing):
        resolve(inputs, replace(spec, binary=None), adapter, out, platform)


def test_default_expert_sources_are_resolved_by_the_native_engine(tmp_path):
    inputs, spec, _, adapter, out = setup(tmp_path, automatic=True)
    result = resolve(inputs, spec, adapter, out)
    assert result.code == 0
    value = parse((out / "settings.ssd").read_text(), str(out / "settings.ssd"))
    assert value.at("expert.source").origin == "default"
    assert "--defer-experts" not in result.argv
    assert not (out / "artifacts").exists()  # no index is built


def test_extra_shards_reach_the_facts_and_the_server(tmp_path):
    # A model whose per-layer embedding table lies apart from it: the engine, given the table as
    # a --shard, names it among the files the model loads from, and so does the launch.
    inputs, spec, host, adapter, out = setup(tmp_path, automatic=True)
    table = tmp_path / "tables" / "engram table.gguf"
    table.parent.mkdir()
    table.write_bytes(b"GGUF")
    facts = dict(host["model_facts"], paths=[spec.model, str(table)])
    host["model_facts"] = facts
    asked = []

    def observe(fact):
        asked.append(fact)
        return adapter(fact)

    values = (str(table), "a.gguf,b.gguf")
    result = resolve(inputs, replace(spec, shards=values), observe, out)
    assert result.code == 0
    binary = next(fact.arguments[0] for fact in asked if fact.name == "model_facts")
    assert [fact.arguments for fact in asked if fact.name == "model_facts"] == [
        (binary, spec.model, *values)
    ]
    start = result.argv.index("-m")
    assert list(result.argv[start : start + 6]) == ["-m", spec.model] + [
        "--shard",
        values[0],
        "--shard",
        values[1],
    ]
    value = parse((out / "settings.ssd").read_text(), str(out / "settings.ssd"))
    assert value.at("expert.source").origin == "default"

    table.unlink()
    with pytest.raises(ValueError, match="missing GGUF file: .*engram table.gguf"):
        resolve(inputs, replace(spec, shards=values), adapter, tmp_path / "other")


@pytest.mark.parametrize("option", ["--shard", "--ple", "--ple=t.gguf", "--shard=t.gguf"])
def test_extra_shards_are_a_typed_launch_option(tmp_path, option):
    inputs, spec, _, adapter, out = setup(tmp_path)
    with pytest.raises(ValueError, match="explicit typed launch options"):
        resolve(replace(inputs, extra=(option, "t.gguf")), spec, adapter, out)


@pytest.mark.parametrize("option", ["--no-ssd-experts", "--no_ssd_experts"])
def test_no_ssd_experts_cannot_bypass_managed_options(tmp_path, option):
    inputs, spec, _, adapter, out = setup(tmp_path)
    parser = argparse.ArgumentParser()
    typed_command.add_arguments(parser)
    args = parser.parse_args(
        ["--dry-run", "--model", spec.model, "--runtime-policy", "policy.json", "--", option]
    )
    assert not typed_command.specification(args).no_ssd_experts
    with pytest.raises(ValueError, match="explicit typed launch options"):
        resolve(replace(inputs, extra=typed_command.inputs(args).extra), spec, adapter, out)


def test_the_launch_command_takes_extra_shards_as_given():
    parser = argparse.ArgumentParser()
    typed_command.add_arguments(parser)
    args = parser.parse_args(
        ["--dry-run", "--model", "m.gguf", "--runtime-policy", "p.json"]
        + ["--ple", "t.gguf", "--shard", 'a.gguf,"b,c.gguf"']
    )
    assert args.shards == ["t.gguf", 'a.gguf,"b,c.gguf"']
    assert typed_command.specification(args).shards == ("t.gguf", 'a.gguf,"b,c.gguf"')


@pytest.mark.parametrize(
    "name", ["GGML_KIMI_CPU_SINK_THREADS", "TASK3_PREFETCH", "SETTINGS", "TRACE_ENV"]
)
def test_retired_inputs_fail_by_name_without_value(name):
    with pytest.raises(ValueError) as error:
        reject_legacy_environment({name: "PRIVATE-OLD-CONTROL"})
    assert name in str(error.value) and "PRIVATE-OLD-CONTROL" not in str(error.value)


@pytest.mark.parametrize(
    "extra",
    [
        ("-mwrong",),
        ("--model=wrong",),
        ("--port=8",),
        ("--ssd-prefetch-depth", "8"),
        ("--ssd_prefetch_depth", "8"),
        ("-np2",),
        ("--threads=9",),
        ("--threads_batch", "9"),
        ("--ubatch-size", "64"),
    ],
)
def test_cannot_override_index_model_or_owned_listener(tmp_path, extra):
    inputs, spec, _, adapter, out = setup(tmp_path)
    with pytest.raises(ValueError, match="explicit typed"):
        resolve(replace(inputs, extra=extra), spec, adapter, out)
    assert not (out / "settings.ssd").exists()


@pytest.mark.parametrize(
    "fact,value,message",
    [
        ("cgroup_v2", False, "cgroup v2"),
        ("gpu_available", False, "nvidia-smi"),
    ],
)
def test_resource_preparation_refuses_before_materialized_settings(tmp_path, fact, value, message):
    inputs, spec, host, _, out = setup(tmp_path)
    host[fact] = value
    adapter = RecordedArtifacts(inputs, host)
    with pytest.raises(ValueError, match=message):
        resolve(inputs, spec, adapter, out)
    assert not (out / "settings.ssd").exists()


def test_without_systemd_the_bounded_cgroup_is_the_scope(tmp_path):
    inputs, spec, host, _, out = setup(tmp_path)
    host.update(systemd=False, scope_memory=[str(4 << 30), "0"])
    result = resolve(inputs, spec, RecordedArtifacts(inputs, host), out)
    assert result.code == 0 and result.scope == () and result.argv


@pytest.mark.parametrize(
    "limits",
    [
        ["max", "0"],  # no --memory
        [str(4 << 30), "max"],  # --memory-swap -1
        [str(4 << 30), str(4 << 30)],  # --memory without --memory-swap
        [str(2 << 30), "0"],  # a budget the container does not hold
        ["", ""],  # cgroup v1, or no memory controller
    ],
)
def test_without_systemd_an_unbounded_cgroup_is_refused(tmp_path, limits):
    inputs, spec, host, _, out = setup(tmp_path)
    host.update(systemd=False, scope_memory=limits)
    with pytest.raises(ValueError, match="set --memory and --memory-swap to the same size"):
        resolve(inputs, spec, RecordedArtifacts(inputs, host), out)
    assert not (out / "settings.ssd").exists()


def test_an_unbounded_cgroup_is_refused_before_the_strategy_runs(tmp_path):
    # The strategy may run the engine (a decode probe loads the model): refuse first.
    inputs, spec, host, _, out = setup(tmp_path)
    host.update(systemd=False, scope_memory=["max", "0"])
    recorded, asked = RecordedArtifacts(inputs, host), []

    def observe(fact):
        asked.append(fact.name)
        return recorded(fact)

    with pytest.raises(ValueError, match="--memory-swap"):
        resolve(inputs, replace(spec, strategy=True), observe, out)
    assert not {"machine_characteristics", "runtime_facts", "decode_probe"} & set(asked)


@pytest.mark.parametrize(
    "host,address",
    [("127.0.0.1", "127.0.0.1"), ("0.0.0.0", "127.0.0.1"), ("127.0.0.2", "127.0.0.2")],
)
def test_runtime_uses_typed_resolution_and_keeps_owned_process_port(
    tmp_path, monkeypatch, host, address
):
    inputs, spec, _, adapter, out = setup(tmp_path)
    spec = replace(spec, host=host)
    effects = Effects()
    owner = Owner(effects)
    captured = {}
    monkeypatch.setattr(runtime, "LiveArtifacts", lambda *a, **kw: adapter)

    def native(at):
        captured["address"] = at
        return effects

    monkeypatch.setattr(runtime, "NativeEffects", native)

    def owned(result, directory, execution_policy, *, reservation):
        assert execution_policy.platform == "linux"
        assert reservation is effects.reservation
        captured.update(result=result, directory=directory)
        return owner

    # Keep the real Runtime→Engine wiring, replacing only OS ownership effects.
    monkeypatch.setattr(runtime, "OwnedProcess", owned)
    monkeypatch.setattr(effects, "reservation", object(), raising=False)
    value = runtime.Runtime(
        inputs, policy(tmp_path, "linux"), host=object(), emit=lambda _: None, configuration=spec
    )
    engine = value.engine(
        str(out),
        8080,
        4,
        "all",
        "",
        [],
        configured=parse(Path(spec.settings_file).read_text(), spec.settings_file),
    )
    assert engine.ok and captured["result"].argv[1:3] == ("-m", spec.model)
    argv = captured["result"].argv
    assert argv[argv.index("--host") + 1] == host and captured["address"] == address
    env = dict(captured["result"].effective_environment)
    assert "INFERSSD_DEBUG" not in env  # controller observes JSONL without debug logging
    assert "GGML_KIMI_CPU_SINK_TRACE" not in env and "LLAMA_SERVER_PORT" not in env
    engine.stop()
    assert effects.events[-1] == ("busy", 8080)


@pytest.mark.parametrize("host", ["localhost", "::1", "127.0.1"])
def test_launch_refuses_a_host_that_is_not_an_ipv4_address(tmp_path, host):
    inputs, spec, _, adapter, out = setup(tmp_path)
    with pytest.raises(ValueError, match="IPv4 address"):
        resolve(inputs, replace(spec, host=host), adapter, out)


def test_busy_port_refuses_before_claim_or_owner(tmp_path, monkeypatch):
    effects = Effects(busy=True)
    monkeypatch.setattr(runtime, "NativeEffects", lambda _address: effects)
    value = runtime.Runtime(
        LaunchInput("/unused", ()),
        policy(tmp_path),
        host=object(),
        emit=lambda _: None,
        configuration=LaunchSpec("/unused", 8080),
    )
    with pytest.raises(ValueError, match="already in use"):
        value.engine(str(tmp_path / "run"), 8080, 0, "static", "", [])
    assert effects.events == [("busy", 8080)]


def test_typed_command_prepares_native_file_without_executing_or_recording_secrets(
    tmp_path, monkeypatch
):
    inputs, spec, host, _, out = setup(tmp_path)
    contract = tmp_path / "policy.json"
    contract.write_text(json.dumps(asdict(policy(tmp_path, "linux"))))
    facts = tmp_path / "facts.json"
    facts.write_text(json.dumps(host))
    receipt = tmp_path / "resolution.json"
    monkeypatch.setattr("os.environ", session(inputs.environment, tmp_path))
    assert (
        main(
            [
                "--dry-run",
                "--platform",
                "linux",
                "--repo",
                inputs.repo,
                "--model",
                spec.model,
                "--profile",
                "muse",
                "--binary",
                spec.binary,
                "--settings",
                spec.settings_file,
                "--set",
                "prefetch.depth=2",
                "--cpus",
                "0-2,4",
                "--batch-threads",
                "3",
                "--runtime-policy",
                str(contract),
                "--host-facts",
                str(facts),
                "--output-dir",
                str(out),
                "--result",
                str(receipt),
            ]
        )
        == 0
    )
    assert (out / "settings.ssd").exists() and (out / ".inferssd-owner").exists()
    assert not (out / "runtime.json").exists()
    assert "never-persist" not in receipt.read_text()
    argv = json.loads(receipt.read_text())["argv"]
    assert "--ssd-prefetch-depth" in argv
    pools = argv[argv.index("-t") : argv.index("--chat-template-file")]
    strict = ["--cpu-strict", "1", "--cpu-strict-batch", "1"]
    assert pools == ["-t", "4", "-tb", "3", "-C", "0x17", "-Cb", "0x17"] + strict


def test_omitted_output_directory_creates_a_new_run_directory(tmp_path, monkeypatch, capsys):
    inputs, spec, host, _, _ = setup(tmp_path)
    contract = tmp_path / "policy.json"
    contract.write_text(json.dumps(asdict(policy(tmp_path, "linux"))))
    facts = tmp_path / "facts.json"
    facts.write_text(json.dumps(host))
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setattr("os.environ", session(inputs.environment, tmp_path))
    command = [
        "--dry-run",
        "--platform",
        "linux",
        "--model",
        spec.model,
        "--profile",
        "muse",
    ]
    command += ["--binary", spec.binary, "--repo", inputs.repo, "--settings", spec.settings_file]
    command += ["--runtime-policy", str(contract), "--host-facts", str(facts)]
    assert main(command) == 0 and main(command) == 0
    runs = sorted((work / "runs").iterdir())
    assert len(runs) == 2 and all((run / "settings.ssd").exists() for run in runs)
    assert str(runs[0]) in capsys.readouterr().err


def test_owned_snapshot_does_not_reread_mutated_settings_file(tmp_path):
    inputs, spec, _, adapter, out = setup(tmp_path)
    configured = parse(Path(spec.settings_file).read_text(), spec.settings_file)
    Path(spec.settings_file).unlink()
    assert resolve(inputs, spec, adapter, out, configured=configured).code == 0


@pytest.mark.parametrize("threads", [4, 8])
def test_mac_measured_prefill_threads_are_explicit_and_preserved(tmp_path, threads):
    inputs, spec, _, adapter, out = setup(tmp_path, "darwin")
    spec = replace(spec, threads=Threads(threads, 12))
    result = resolve(inputs, spec, adapter, out, "darwin")
    assert result.argv[result.argv.index("-t") + 1] == str(threads)
    assert result.argv[result.argv.index("-tb") + 1] == "12"
    assert "-C" not in result.argv and "--cpu-strict" not in result.argv
    launch = json.loads(result.outputs[-1].text)["launch"]
    assert launch["decode_threads"] == threads and launch["batch_threads"] == 12


@pytest.mark.parametrize(
    "threads,decode,batch,mask",
    [
        (Threads(6), "6", "6", None),
        (Threads(batch=5), None, "5", None),
        (Threads(cpus=(5, 0, 9)), "3", "3", "0x221"),
        (Threads(2, 3, (64, 1, 2)), "2", "3", hex((1 << 64) | 6)),
    ],
)
def test_threadpool_counts_and_strict_cpu_masks_reach_native_argv(
    tmp_path, threads, decode, batch, mask
):
    inputs, spec, _, adapter, out = setup(tmp_path)
    # Decode participants bound only the decode pool, the one that runs decode.
    spec = replace(spec, overrides=spec.overrides + (("cpu.decode_participants", "2"),))
    result = resolve(inputs, replace(spec, threads=threads), adapter, out)
    argv = list(result.argv)
    assert (argv[argv.index("-t") + 1] if "-t" in argv else None) == decode
    assert argv[argv.index("-tb") + 1] == batch
    if mask is None:
        assert not {"-C", "-Cb", "--cpu-strict", "--cpu-strict-batch"} & set(argv)
    else:
        assert argv[argv.index("-C") + 1] == argv[argv.index("-Cb") + 1] == mask
        assert argv[argv.index("--cpu-strict") + 1] == "1"
        assert argv[argv.index("--cpu-strict-batch") + 1] == "1"
    launch = json.loads(result.outputs[-1].text)["launch"]
    assert launch["cpus"] == sorted(threads.cpus)


@pytest.mark.parametrize(
    "platform,threads,overrides,message",
    [
        ("linux", Threads(batch=0), (), "thread counts"),
        ("linux", Threads(batch=-1), (), "thread counts"),
        ("linux", Threads(batch=257), (), "thread counts"),
        ("linux", Threads(batch=True), (), "thread counts"),
        ("linux", Threads(decode=0), (), "thread counts"),
        ("linux", Threads(cpus=(512,)), (), "strict CPUs"),
        ("linux", Threads(cpus=(1, 1)), (), "strict CPUs"),
        ("linux", Threads(3, cpus=(0, 1)), (), "exceed the strict CPUs"),
        ("linux", Threads(batch=3, cpus=(0, 1)), (), "exceed the strict CPUs"),
        ("darwin", Threads(cpus=(0, 1)), (), "cannot pin"),
        ("linux", Threads(cpus=(0, 1)), (("cpu.io_cpus", "1"),), "overlaps"),
        ("linux", Threads(2, 4), (("cpu.decode_participants", "3"),), "decode_participants"),
        ("linux", Threads(cpus=(0, 1), decode_cpus=(0, 1)), (), "excludes a CPU set"),
        ("linux", Threads(3, 8, (), (0, 1)), (), "exceeds the decode CPUs"),
        ("darwin", Threads(decode_cpus=(0, 1)), (), "cannot pin"),
        ("linux", Threads(2, 8, (), (0, 1)), (("cpu.io_cpus", "1"),), "overlaps"),
    ],
)
def test_bad_explicit_threads_refused_before_native_file(
    tmp_path, platform, threads, overrides, message
):
    inputs, spec, _, adapter, out = setup(tmp_path, platform)
    spec = replace(spec, threads=threads, overrides=spec.overrides + overrides)
    with pytest.raises(ValueError, match=message):
        resolve(inputs, spec, adapter, out, platform)
    assert not (out / "settings.ssd").exists()


def test_decode_cpus_pin_only_the_decode_pool(tmp_path):
    inputs, spec, _, adapter, out = setup(tmp_path)
    threads = Threads(None, 19, (), (5, 6, 7, 8, 9, 15, 16, 17, 18, 19))
    result = resolve(inputs, replace(spec, threads=threads), adapter, out)
    argv = list(result.argv)
    assert argv[argv.index("-t") : argv.index("-t") + 4] == ["-t", "10", "-tb", "19"]
    assert argv[argv.index("-C") + 1] == hex(0b11111000001111100000)
    assert argv[argv.index("--cpu-strict") + 1] == "1"
    # The batch pool has its own count and no mask: it never inherits the decode CPUs.
    assert not {"-Cb", "--cpu-strict-batch"} & set(argv)
    launch = json.loads(result.outputs[-1].text)["launch"]
    assert (launch["cpus"], launch["decode_cpus"]) == ([], list(threads.decode_cpus))


def test_prompt_cache_on_disk_per_model(tmp_path):
    # The cache is named from the model's path, which follows this host's conventions.
    platform = "windows" if sys.platform == "win32" else "linux"
    inputs, spec, _, adapter, out = setup(tmp_path, platform)
    result = resolve(inputs, spec, adapter, out, platform)
    assert result.argv[result.argv.index("--cache-ram") + 1] == "0"
    assert "--cache-disk" not in result.argv
    second = tmp_path / "second"
    second.mkdir()
    cache = str(tmp_path / "prompts")
    result = resolve(inputs, replace(spec, prompt_cache=cache), adapter, second, platform)
    argv = list(result.argv)
    assert argv[argv.index("--cache-disk") + 1] == str(Path(cache) / "model")
    assert argv[argv.index("--cache-disk-mib") + 1] == "4096" and "--cache-ram" not in argv
    # a launch may name its own limit
    third = tmp_path / "third"
    third.mkdir()
    limited = replace(spec, prompt_cache=cache, prompt_cache_mib=1024)
    argv = list(resolve(inputs, limited, adapter, third, platform).argv)
    assert argv[argv.index("--cache-disk-mib") + 1] == "1024"
    # a launch records the engine's per-layer events unless it says not to
    assert "--ssd-no-layer-events" not in argv
    fourth = tmp_path / "fourth"
    fourth.mkdir()
    quiet = replace(spec, prompt_cache=cache, layer_events=False)
    argv = list(resolve(inputs, quiet, adapter, fourth, platform).argv)
    assert argv[argv.index("--ssd-telemetry") + 2] == "--ssd-no-layer-events"
    # the prefix caches that came with the model, in a directory named as its prompt cache's
    assert "--prefix-cache" not in argv
    fifth = tmp_path / "fifth"
    fifth.mkdir()
    prefixes = str(tmp_path / "prefix-cache")
    with_prefixes = replace(spec, prompt_cache=cache, prefix_cache=prefixes)
    argv = list(resolve(inputs, with_prefixes, adapter, fifth, platform).argv)
    assert argv[argv.index("--prefix-cache") + 1] == str(Path(prefixes) / "model")


def test_explicit_main_gpu_selects_one_visible_device(tmp_path):
    inputs, spec, _, adapter, out = setup(tmp_path)
    result = resolve(inputs, replace(spec, main_gpu=1), adapter, out)
    assert result.code == 0
    start = result.argv.index("--split-mode")
    assert list(result.argv[start : start + 4]) == ["--split-mode", "none", "--main-gpu", "1"]


@pytest.mark.parametrize("platform", ["linux", "windows"])
def test_explicit_ratios_select_layer_mode(tmp_path, platform):
    inputs, spec, _, adapter, out = setup(tmp_path, platform)
    template = str(Path(inputs.repo) / "engine/models/templates/muse-spark.jinja")
    result = resolve(
        inputs, replace(spec, template=template, tensor_split="0,2,1"), adapter, out, platform
    )
    start = result.argv.index("--split-mode")
    assert list(result.argv[start : start + 4]) == [
        "--split-mode",
        "layer",
        "--tensor-split",
        "0,2,1",
    ]


@pytest.mark.parametrize(
    "options",
    [
        {"tensor_split": "0,0"},
        {"tensor_split": "NaN,1"},
        {"tensor_split": "inf,0"},
        {"tensor_split": "-1,1"},
        {"tensor_split": "1,,2"},
        {"tensor_split": "1,1", "main_gpu": 0},
        {"tensor_split": "1", "split_mode": "none"},
        {"main_gpu": -1},
        {"main_gpu": 1, "split_mode": "layer"},
    ],
)
def test_invalid_gpu_placement_is_refused(tmp_path, options):
    inputs, spec, _, adapter, out = setup(tmp_path)
    with pytest.raises(ValueError, match="--(main-gpu|tensor-split)"):
        resolve(inputs, replace(spec, **options), adapter, out)


def test_sizes_default_to_the_context_and_batch():
    assert (LaunchSpec("m", 1).context, LaunchSpec("m", 1).batch) == (None, None)


@pytest.mark.parametrize(
    "extra",
    [
        ("--fit=on",),
        ("--chat-template-file", "other"),
        ("--chat-template-kwargs", "{}"),
        ("--cache-disk", "/tmp/x"),
        ("--prefix-cache", "/tmp/x"),
        ("--cache-ram", "8192"),
        ("-ngl0",),
        ("--cpu-moe",),
        ("--no-host",),
        ("--tensor-split=1,0",),
        ("-otbad",),
        ("--cpu-mask=ff",),
        ("-Cr", "0-3"),
        ("-Cb0xff",),
        ("--cpu_strict", "0"),
        ("--cpu-strict-batch", "0"),
    ],
)
def test_extra_cannot_replace_selected_native_placement(tmp_path, extra):
    inputs, spec, _, adapter, out = setup(tmp_path)
    with pytest.raises(ValueError, match="explicit typed"):
        resolve(replace(inputs, extra=extra), spec, adapter, out)


@pytest.mark.parametrize("explicit,expected", [(False, 1), (True, 0)])
def test_deepseek_profile_materializes_model_policy_and_preserves_explicit_values(
    tmp_path, explicit, expected
):
    inputs, spec, _, adapter, out = setup(tmp_path)
    inputs = replace(inputs, profile="dsv")
    (Path(inputs.repo) / "engine/models/templates/deepseek-ai-DeepSeek-V4.1.jinja").write_text(
        "template"
    )
    if explicit:
        spec = replace(
            spec,
            overrides=spec.overrides + (("model.engram_prefetch", "0"), ("model.hc_fused", "0")),
        )
    result = resolve(inputs, spec, adapter, out)
    assert result.code == 0
    native = parse((out / "settings.ssd").read_text(), overrides=spec.overrides)
    assert native.at("model.engram_prefetch").value == expected
    assert native.at("model.hc_fused").value == expected
    # Earlier turns keep their thinking, so a history rendered again matches the cache.
    argv = list(result.argv)
    assert argv[argv.index("--chat-template-kwargs") + 1] == '{"drop_thinking": false}'
    assert argv.index("--chat-template-kwargs") == argv.index("--chat-template-file") + 2


@pytest.mark.parametrize("profile", ["qwen4exp", "qwen35moe"])
def test_qwen_profiles_launch_with_the_template_in_their_gguf(tmp_path, profile):
    inputs, spec, _, adapter, out = setup(tmp_path)
    inputs = replace(inputs, profile=profile)
    result = resolve(inputs, spec, adapter, out)
    assert result.code == 0 and "--chat-template-file" not in result.argv
    explicit = tmp_path / "chosen.jinja"
    explicit.write_text("chosen")
    second = tmp_path / "second"
    second.mkdir()
    result = resolve(inputs, replace(spec, template=str(explicit)), adapter, second)
    assert result.argv[result.argv.index("--chat-template-file") + 1] == str(explicit)


def test_unknown_profile_refused_before_native_file(tmp_path):
    inputs, spec, _, adapter, out = setup(tmp_path)
    with pytest.raises(ValueError, match="dsv, muse, kimi-k3, qwen4exp, qwen3next, qwen35moe"):
        resolve(replace(inputs, profile="qwen"), spec, adapter, out)
    assert not (out / "settings.ssd").exists()


def qwen_like(arch="qwen4exp"):
    return moe(
        arch,
        layers=2,
        experts=8,
        used=2,
        latent=256,
        hidden=256,
        gate=Q8_0,
        up=Q8_0,
        down=Q8_0,
    )


@pytest.mark.parametrize(
    "layout, profile",
    [
        (deepseek_like, "dsv"),
        (muse_like, "muse"),
        (qwen_like, "qwen4exp"),
        (partial(qwen_like, "qwen35moe"), "qwen35moe"),
        (partial(qwen_like, "kimi-k3"), "kimi-k3"),
    ],
)
def test_the_profile_follows_the_gguf_architecture(tmp_path, layout, profile):
    inputs, spec, host, adapter, out = setup(tmp_path)
    model = model_file(tmp_path / "model.gguf", host, *layout())
    (Path(inputs.repo) / "engine/models/templates/deepseek-ai-DeepSeek-V4.1.jinja").write_text("t")
    result = resolve(replace(inputs, profile=""), replace(spec, model=model), adapter, out)
    assert json.loads(result.outputs[-1].text)["profile"] == profile
    argv = list(result.argv)
    assert argv[argv.index("--fit") + 1] == "on"
    assert argv[argv.index("-ngl") + 1] == "auto"
    templates = {"dsv": "deepseek-ai-DeepSeek-V4.1.jinja", "muse": "muse-spark.jinja"}
    if profile in templates:
        assert argv[argv.index("--chat-template-file") + 1].endswith(templates[profile])
    else:
        assert "--chat-template-file" not in argv
    # DeepSeek-V4.1's own generation config; the GGUF carries none.
    sampling = ["--temp", "1.0", "--top-p", "0.95", "--top-k", "0", "--min-p", "0"]
    if profile == "dsv":
        assert argv[argv.index("--temp") : argv.index("--temp") + 8] == sampling
    else:
        assert "--temp" not in argv


def test_an_explicit_profile_overrides_the_architecture(tmp_path):
    inputs, spec, host, adapter, out = setup(tmp_path)
    model = model_file(tmp_path / "model.gguf", host, *deepseek_like())
    result = resolve(replace(inputs, profile="muse"), replace(spec, model=model), adapter, out)
    assert json.loads(result.outputs[-1].text)["profile"] == "muse" and "--temp" not in result.argv


@pytest.mark.parametrize("platform", ["darwin", "windows"])
@pytest.mark.parametrize("architecture,resident", [("qwen3moe", False), ("qwen35moe", True)])
def test_routed_models_can_use_the_standard_loader(tmp_path, platform, architecture, resident):
    inputs, spec, host, adapter, out = setup(tmp_path, platform, automatic=True)
    tensors, kv = moe(
        architecture,
        layers=1,
        experts=4,
        used=2,
        latent=256,
        hidden=256,
        gate=Q8_0,
        up=Q8_0,
        down=Q8_0,
    )
    model = model_file(tmp_path / "other.gguf", host, tensors, kv)
    result = resolve(
        replace(inputs, profile=""),
        replace(spec, model=model, no_ssd_experts=resident),
        adapter,
        out,
        platform=platform,
    )
    assert result.code == 0
    assert "--defer-experts" not in result.argv
    assert json.loads(result.outputs[-1].text)["effective"]["values"]["expert.source"] == []


@pytest.mark.parametrize("cache_enabled", [True, False])
def test_multimodal_launch_preserves_configured_prompt_caches(tmp_path, cache_enabled):
    platform = "windows" if sys.platform == "win32" else "linux"
    inputs, spec, host, adapter, out = setup(tmp_path, platform, automatic=True)
    projector = tmp_path / "projector.gguf"
    projector.write_bytes(b"GGUF")
    host["model_facts"]["projector"] = {"files": [str(projector)], "tensor_bytes": 123}
    spec = replace(spec, mmproj=str(projector))
    if cache_enabled:
        spec = replace(
            spec,
            prompt_cache=str(tmp_path / "cache"),
            prompt_cache_mib=512,
            prefix_cache=str(tmp_path / "prefixes"),
        )
    argv = resolve(inputs, spec, adapter, out, platform).argv
    assert argv[argv.index("--mmproj") + 1] == str(projector)
    if cache_enabled:
        assert argv[argv.index("--cache-disk") + 1] == str(tmp_path / "cache" / "model")
        assert argv[argv.index("--cache-disk-mib") + 1] == "512"
        assert argv[argv.index("--prefix-cache") + 1] == str(tmp_path / "prefixes" / "model")
        assert "--cache-ram" not in argv
    else:
        assert argv[argv.index("--cache-ram") + 1] == "0"
        assert not {"--cache-disk", "--cache-disk-mib", "--prefix-cache"} & set(argv)


def test_the_users_sampling_wins(tmp_path):
    inputs, spec, host, adapter, out = setup(tmp_path)
    model = model_file(tmp_path / "model.gguf", host, *deepseek_like())
    (Path(inputs.repo) / "engine/models/templates/deepseek-ai-DeepSeek-V4.1.jinja").write_text("t")
    inputs = replace(inputs, profile="", extra=("--temp", "0.6", "--top-k=40"))
    argv = list(resolve(inputs, replace(spec, model=model), adapter, out).argv)
    assert argv[-3:] == ["--temp", "0.6", "--top-k=40"] and argv.count("--temp") == 1
    assert "--top-k" not in argv and argv[argv.index("--top-p") + 1] == "0.95"
    assert argv[argv.index("--min-p") + 1] == "0"
