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
from test_strategy_inputs import F32, Q8_0, deepseek_like, moe, muse_like, recorded_facts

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
    model = model_file(root / "model.gguf", host, tensors, {})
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


def test_the_engine_reads_the_experts_from_the_model_files_by_default(tmp_path):
    inputs, spec, _, adapter, out = setup(tmp_path, automatic=True)
    result = resolve(inputs, spec, adapter, out)
    assert result.code == 0
    value = parse((out / "settings.ssd").read_text(), str(out / "settings.ssd"))
    assert value.at("expert.source").value == (str(Path(spec.model).resolve()),)
    assert "source=model" in value.at("expert.source").receipt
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
    assert value.at("expert.source").value == (spec.model, str(table))

    table.unlink()
    with pytest.raises(ValueError, match="missing GGUF file: .*engram table.gguf"):
        resolve(inputs, replace(spec, shards=values), adapter, tmp_path / "other")


@pytest.mark.parametrize("option", ["--shard", "--ple", "--ple=t.gguf", "--shard=t.gguf"])
def test_extra_shards_are_a_typed_launch_option(tmp_path, option):
    inputs, spec, _, adapter, out = setup(tmp_path)
    with pytest.raises(ValueError, match="explicit typed launch options"):
        resolve(replace(inputs, extra=(option, "t.gguf")), spec, adapter, out)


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

    def native(at, *, bind_address=None):
        captured["address"] = at
        captured["bind_address"] = bind_address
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
    assert (
        argv[argv.index("--host") + 1] == host
        and captured["address"] == address
        and captured["bind_address"] == host
    )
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
    monkeypatch.setattr(runtime, "NativeEffects", lambda _address, **_kw: effects)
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
    pools = argv[argv.index("-t") : argv.index("-t") + 12]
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
    assert "--chat-template-file" not in argv  # the kwargs go to the template the GGUF carries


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
    with pytest.raises(ValueError, match="dsv, muse, kimi-k3, qwen4exp, qwen35moe"):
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
        (partial(qwen_like, "minimax-m3"), "minimax-m3"),
    ],
)
def test_the_profile_follows_the_gguf_architecture(tmp_path, layout, profile):
    inputs, spec, host, adapter, out = setup(tmp_path)
    model = model_file(tmp_path / "model.gguf", host, *layout())
    result = resolve(replace(inputs, profile=""), replace(spec, model=model), adapter, out)
    assert json.loads(result.outputs[-1].text)["profile"] == profile
    argv = list(result.argv)
    assert argv[argv.index("--fit") + 1] == ("on" if profile == "kimi-k3" else "off")
    assert argv[argv.index("-ngl") + 1] == ("auto" if profile == "kimi-k3" else "99")
    assert "--chat-template-file" not in argv  # every profile renders with its GGUF's template
    # DeepSeek-V4.1's own generation config; the GGUF carries none.
    sampling = ["--temp", "1.0", "--top-p", "0.95", "--top-k", "0", "--min-p", "0"]
    if profile == "dsv":
        assert argv[argv.index("--temp") : argv.index("--temp") + 8] == sampling
    else:
        assert "--temp" not in argv


def test_an_explicit_profile_overrides_the_architecture_and_an_unknown_one_is_refused(tmp_path):
    inputs, spec, host, adapter, out = setup(tmp_path)
    model = model_file(tmp_path / "model.gguf", host, *deepseek_like())
    result = resolve(replace(inputs, profile="muse"), replace(spec, model=model), adapter, out)
    assert json.loads(result.outputs[-1].text)["profile"] == "muse" and "--temp" not in result.argv
    tensors, kv = moe(
        "mystery",
        layers=1,
        experts=4,
        used=2,
        latent=256,
        hidden=256,
        gate=Q8_0,
        up=Q8_0,
        down=Q8_0,
    )
    other = model_file(tmp_path / "other.gguf", host, tensors, kv)
    second = tmp_path / "second"
    second.mkdir()
    with pytest.raises(ValueError, match="no model profile for the GGUF architecture mystery"):
        resolve(replace(inputs, profile=""), replace(spec, model=other), adapter, second)


def test_the_users_sampling_wins(tmp_path):
    inputs, spec, host, adapter, out = setup(tmp_path)
    model = model_file(tmp_path / "model.gguf", host, *deepseek_like())
    inputs = replace(inputs, profile="", extra=("--temp", "0.6", "--top-k=40"))
    argv = list(resolve(inputs, replace(spec, model=model), adapter, out).argv)
    assert argv[-3:] == ["--temp", "0.6", "--top-k=40"] and argv.count("--temp") == 1
    assert "--top-k" not in argv and argv[argv.index("--top-p") + 1] == "0.95"
    assert argv[argv.index("--min-p") + 1] == "0"


def test_huggingface_snapshot_symlinks_keep_split_filenames(tmp_path):
    """A Hugging Face snapshot symlink to a content-addressed blob keeps its split filename."""
    from inferssd.launch import typed_command

    blobs = tmp_path / "blobs"
    blobs.mkdir()
    blob_model = blobs / "cb384946fd222a4e6c7e91aab996b568"
    blob_mmproj = blobs / "991234abcdef567890abcdef12345678"
    blob_draft = blobs / "deadbeef0123456789abcdef01234567"
    for blob in (blob_model, blob_mmproj, blob_draft):
        blob.write_bytes(b"GGUF")

    snapshot = tmp_path / "snapshots" / "rev1" / "UD-IQ1_S"
    snapshot.mkdir(parents=True)
    link_model = snapshot / "Model-UD-IQ1_S-00001-of-00005.gguf"
    link_mmproj = snapshot / "mmproj-Model-F16.gguf"
    link_draft = snapshot / "mtp-Model-Q8_0.gguf"
    try:
        link_model.symlink_to(blob_model)
        link_mmproj.symlink_to(blob_mmproj)
        link_draft.symlink_to(blob_draft)
    except OSError:
        pytest.skip("symlinks unavailable on this platform")

    parser = argparse.ArgumentParser()
    typed_command.add_command(parser.add_subparsers(dest="command", required=True))
    parsed = parser.parse_args(
        [
            "launch",
            "--dry-run",
            "--runtime-policy",
            str(tmp_path / "policy.json"),
            "--model",
            str(link_model),
            "--mmproj",
            str(link_mmproj),
            "--draft-model",
            str(link_draft),
        ]
    )
    built = typed_command.specification(parsed)
    expected_model = str(snapshot.resolve() / link_model.name)
    expected_mmproj = str(snapshot.resolve() / link_mmproj.name)
    expected_draft = str(snapshot.resolve() / link_draft.name)
    assert built.model == expected_model
    assert built.mmproj == expected_mmproj

    inputs, spec, host, adapter, out = setup(tmp_path, automatic=True)
    host["model_facts"] = dict(host["model_facts"], paths=[expected_model])
    asked = []

    def observe(fact):
        asked.append(fact)
        return adapter(fact)

    result = resolve(
        inputs,
        replace(spec, model=str(link_model), mmproj=str(link_mmproj), draft_model=str(link_draft)),
        observe,
        out,
    )
    assert result.code == 0
    model_facts_calls = [fact.arguments for fact in asked if fact.name == "model_facts"]
    assert len(model_facts_calls) == 1
    assert model_facts_calls[0][1] == expected_model
    argv = list(result.argv)
    assert argv[argv.index("-m") + 1] == expected_model
    assert argv[argv.index("--mmproj") + 1] == expected_mmproj
    assert argv[argv.index("--spec-draft-model") + 1] == expected_draft


def test_directory_symlink_with_dotdot_selects_native_target(tmp_path):
    """A directory link followed by '..' must resolve the same file the OS opens."""
    from inferssd.launch import typed_command

    root_file = tmp_path / "m.gguf"
    root_file.write_bytes(b"ROOT")
    models_dir = tmp_path / "models"
    quant_dir = models_dir / "quant"
    quant_dir.mkdir(parents=True)
    target_file = models_dir / "m.gguf"
    target_file.write_bytes(b"MODELS")
    current = tmp_path / "current"
    try:
        current.symlink_to(quant_dir, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks unavailable on this platform")

    traversing = current / ".." / "m.gguf"
    native_target = traversing.resolve()
    parser = argparse.ArgumentParser()
    typed_command.add_command(parser.add_subparsers(dest="command", required=True))
    parsed = parser.parse_args(
        [
            "launch",
            "--dry-run",
            "--runtime-policy",
            str(tmp_path / "p.json"),
            "--model",
            str(traversing),
        ]
    )
    built = typed_command.specification(parsed)
    assert os.path.samefile(built.model, traversing)
    assert Path(built.model) == native_target
    if sys.platform != "win32":
        assert Path(built.model) == target_file.resolve()
        assert Path(built.model).read_bytes() == b"MODELS"

    inputs, spec, host, adapter, out = setup(tmp_path, automatic=True)
    host["model_facts"] = dict(host["model_facts"], paths=[str(native_target)])
    asked = []

    def observe(fact):
        asked.append(fact)
        return adapter(fact)

    result = resolve(inputs, replace(spec, model=str(traversing)), observe, out)
    assert result.code == 0
    model_facts_calls = [fact.arguments for fact in asked if fact.name == "model_facts"]
    assert len(model_facts_calls) == 1
    assert model_facts_calls[0][1] == str(native_target)
    assert result.argv[result.argv.index("-m") + 1] == str(native_target)


def test_split_model_alias_symlinks_resolve_to_shard_set_while_snapshots_stay_linked(tmp_path):
    """Canonical GGUF targets win for aliases/relocated/stale links; blob snapshots keep links."""
    from inferssd.launch import typed_command
    from inferssd.machine.identity import NativeHost
    from inferssd.machine.profile import model_files

    # Target split model with two shards in models/
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    shard1 = models_dir / "Model-00001-of-00002.gguf"
    shard2 = models_dir / "Model-00002-of-00002.gguf"
    shard1.write_bytes(b"S1")
    shard2.write_bytes(b"S2")

    # A directory ending in a separator can itself be the gguf-split output prefix.
    bare1 = shard1.parent / "-00001-of-00002.gguf"
    bare2 = shard1.parent / "-00002-of-00002.gguf"
    bare1.write_bytes(b"B1")
    bare2.write_bytes(b"B2")
    renamed = tmp_path / "Renamed-00001-of-00002.gguf"

    # Relocated split model (shard 1 in split_a/, shard 2 passed via --shard from external/)
    split_a = tmp_path / "split_a"
    split_a.mkdir()
    reloc1 = split_a / "Reloc-00001-of-00002.gguf"
    reloc1.write_bytes(b"R1")
    external_dir = tmp_path / "external"
    external_dir.mkdir()
    reloc2 = external_dir / "Reloc-00002-of-00002.gguf"
    reloc2.write_bytes(b"R2")

    # Two complete revisions with a stale second link in stale/
    rev1_dir = tmp_path / "rev1"
    rev2_dir = tmp_path / "rev2"
    rev1_dir.mkdir()
    rev2_dir.mkdir()
    rev1_s1 = rev1_dir / "Rev-00001-of-00002.gguf"
    rev1_s2 = rev1_dir / "Rev-00002-of-00002.gguf"
    rev2_s1 = rev2_dir / "Rev-00001-of-00002.gguf"
    rev2_s2 = rev2_dir / "Rev-00002-of-00002.gguf"
    for f, data in ((rev1_s1, b"1A"), (rev1_s2, b"1B"), (rev2_s1, b"2A"), (rev2_s2, b"2B")):
        f.write_bytes(data)

    # Case 1: unnumbered alias link active.gguf -> models/Model-00001-of-00002.gguf
    alias = tmp_path / "active.gguf"
    # Case 2: numbered link to only shard 1 while shard 2 lives only in models/
    links_dir = tmp_path / "links"
    links_dir.mkdir()
    single_shard_link = links_dir / "Model-00001-of-00002.gguf"
    # Case 3: renamed numbered link to shard 1 with shard 2 supplied via --shard
    reloc_link = tmp_path / "Active-00001-of-00002.gguf"
    # Case 4: directory of links where shard 1 points to rev2 and shard 2 is stale (rev1)
    stale_dir = tmp_path / "stale"
    stale_dir.mkdir()
    stale_s1 = stale_dir / "Rev-00001-of-00002.gguf"
    stale_s2 = stale_dir / "Rev-00002-of-00002.gguf"
    # Case 5: uppercase .GGUF alias (loader requires lowercase .gguf)
    upper_alias = tmp_path / "Upper-00001-of-00002.GGUF"
    # Case 6: Hugging Face snapshot links to content-addressed blobs (both shards linked)
    blobs_dir = tmp_path / "blobs"
    blobs_dir.mkdir()
    blob1 = blobs_dir / "aaaa1111"
    blob2 = blobs_dir / "bbbb2222"
    blob1.write_bytes(b"B1")
    blob2.write_bytes(b"B2")
    snap_dir = tmp_path / "snapshots" / "rev1"
    snap_dir.mkdir(parents=True)
    snap1 = snap_dir / "Snap-00001-of-00002.gguf"
    snap2 = snap_dir / "Snap-00002-of-00002.gguf"
    try:
        alias.symlink_to(shard1)
        renamed.symlink_to(bare1)
        single_shard_link.symlink_to(shard1)
        reloc_link.symlink_to(reloc1)
        stale_s1.symlink_to(rev2_s1)
        stale_s2.symlink_to(rev1_s2)
        upper_alias.symlink_to(shard1)
        snap1.symlink_to(blob1)
        snap2.symlink_to(blob2)
    except OSError:
        pytest.skip("symlinks unavailable on this platform")

    parser = argparse.ArgumentParser()
    typed_command.add_command(parser.add_subparsers(dest="command", required=True))
    host = NativeHost()

    cases = (
        (
            "alias",
            alias,
            (),
            str(shard1.resolve()),
            {str(shard1.resolve()), str(shard2.resolve())},
        ),
        (
            "directory_prefix",
            renamed,
            (),
            str(bare1.resolve()),
            {str(bare1.resolve()), str(bare2.resolve())},
        ),
        (
            "single_shard",
            single_shard_link,
            (),
            str(shard1.resolve()),
            {str(shard1.resolve()), str(shard2.resolve())},
        ),
        (
            "relocated_shard",
            reloc_link,
            (str(reloc2),),
            str(reloc1.resolve()),
            {str(reloc1.resolve())},
        ),
        (
            "stale_second_link",
            stale_s1,
            (),
            str(rev2_s1.resolve()),
            {str(rev2_s1.resolve()), str(rev2_s2.resolve())},
        ),
        (
            "uppercase_alias",
            upper_alias,
            (),
            str(shard1.resolve()),
            {str(shard1.resolve()), str(shard2.resolve())},
        ),
        (
            "hf_snapshot",
            snap1,
            (),
            str(snap_dir.resolve() / snap1.name),
            {str(blob1.resolve()), str(blob2.resolve())},
        ),
    )

    for label, link, extra_shards, expected, expected_files in cases:
        argv_cli = [
            "launch",
            "--dry-run",
            "--runtime-policy",
            str(tmp_path / f"p-{label}.json"),
            "--model",
            str(link),
        ]
        for shard in extra_shards:
            argv_cli.extend(["--shard", shard])
        parsed = parser.parse_args(argv_cli)
        built = typed_command.specification(parsed)
        assert built.model == expected, label
        assert os.path.samefile(built.model, link), label
        discovered = {path for path, _ in model_files(host, [built.model])}
        assert discovered == expected_files, label

        case_root = tmp_path / f"case-{label}"
        case_root.mkdir()
        inputs, spec, fake_host, adapter, out = setup(case_root, automatic=True)
        fake_host["model_facts"] = dict(fake_host["model_facts"], paths=[expected, *extra_shards])
        asked = []

        def observe(fact, _asked=asked, _adapter=adapter):
            _asked.append(fact)
            return _adapter(fact)

        result = resolve(
            inputs,
            replace(spec, model=str(link), shards=extra_shards),
            observe,
            out,
        )
        assert result.code == 0, label
        facts_calls = [fact.arguments for fact in asked if fact.name == "model_facts"]
        assert len(facts_calls) == 1, label
        assert facts_calls[0][1] == expected, label
        if extra_shards:
            assert facts_calls[0][2:] == extra_shards, label
            assert result.argv[result.argv.index("--shard") + 1] == extra_shards[0], label
        assert result.argv[result.argv.index("-m") + 1] == expected, label
