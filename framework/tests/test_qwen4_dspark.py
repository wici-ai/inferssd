"""Paired parallel drafting (DSpark / DFlash2 / DFlash) on Qwen4: discovery, engine facts,
cost model, unified launch planning, and CLI flags."""

import argparse
import json
import ntpath
import os
from dataclasses import replace
from pathlib import Path
from typing import Optional

import pytest
from test_draft_head import FLASH_SHAPE, NEVER, PAYS, Files, linux_launch, probe, touch
from test_launch_strategy import native, resolved, strategic
from test_strategy_inputs import MXFP4, EngineHost, recorded_facts
from test_strategy_inputs import moe as moe_facts

from inferssd.app import command as app_command
from inferssd.launch import typed_command
from inferssd.launch.live import LiveArtifacts
from inferssd.launch.typed import (
    PAIRED_DRAFT_ARCHITECTURES,
    paired_draft_kind,
    paired_draft_model,
    paired_drafts,
)
from inferssd.launch.types import Fact, LaunchInput
from inferssd.strategy.drafting import drafting
from inferssd.strategy.inputs import (
    combine_paired_facts,
    facts_from_engine,
    model_facts_from,
    model_facts_json,
)
from inferssd.strategy.weights import dense_weights

QWEN4 = "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"


def companion_engine_raw(
    path: str,
    *,
    kind: str = "draft-dflash2",
    block_size: int = 8,
    dense_bytes: int = 4096,
    lookup_bytes: int = 8192,
) -> dict[str, object]:
    """Synthetic --ssd-model-facts JSON for a standalone DFlash / DFlash2 / DSpark companion."""
    tensors: list[dict[str, object]] = [
        {
            "name": "blk.0.attn_q.weight",
            "type": "Q8_0",
            "shape": [64, 64],
            "file": 0,
            "offset": 0,
            "bytes": dense_bytes,
        },
        {
            "name": "output_norm.weight",
            "type": "F32",
            "shape": [64],
            "file": 0,
            "offset": dense_bytes,
            "bytes": 256,
        },
    ]
    metadata: dict[str, object] = {
        "general.architecture": "dflash",
        "dflash.block_size": block_size,
    }
    if kind == "draft-dspark":
        metadata["dflash.sample_from_anchor"] = True
        tensors.append(
            {
                "name": "markov_w1.weight",
                "type": "F16",
                "shape": [32, 128],
                "file": 0,
                "offset": dense_bytes + 256,
                "bytes": lookup_bytes,
            }
        )
        tensors.append(
            {
                "name": "mask_embd.weight",
                "type": "F32",
                "shape": [64, max(1, block_size - 1)],
                "file": 0,
                "offset": dense_bytes + 256 + lookup_bytes,
                "bytes": 512,
            }
        )
    elif kind == "draft-dflash2":
        metadata["dflash.selector_top_k"] = 8
        tensors.append(
            {
                "name": "selector_hidden.weight",
                "type": "Q8_0",
                "shape": [64, 16],
                "file": 0,
                "offset": dense_bytes + 256,
                "bytes": 1024,
            }
        )
        tensors.append(
            {
                "name": "selector_predecessor.weight",
                "type": "F16",
                "shape": [16, 128],
                "file": 0,
                "offset": dense_bytes + 1280,
                "bytes": lookup_bytes // 2,
            }
        )
        tensors.append(
            {
                "name": "selector_successor.weight",
                "type": "F16",
                "shape": [16, 128],
                "file": 0,
                "offset": dense_bytes + 1280 + lookup_bytes // 2,
                "bytes": lookup_bytes // 2,
            }
        )
    return {
        "version": 1,
        "architecture": "dflash",
        "layers": 1,
        "draft_layers": 0,
        "files": [path],
        "metadata": metadata,
        "tensors": tensors,
        "experts": None,
    }


def companion_recorded(path: str, **kwargs: object) -> dict[str, object]:
    raw = companion_engine_raw(path, **kwargs)  # type: ignore[arg-type]
    facts = facts_from_engine(raw)
    read = dense_weights(raw).active_bytes
    return model_facts_json(replace(facts, dense_read_bytes=read))


def test_paired_draft_names_and_kinds():
    assert PAIRED_DRAFT_ARCHITECTURES == frozenset(
        {"deepseek4", "deepseek41", "qwen4exp", "muse-glimmer"}
    )
    assert paired_draft_kind("dspark-Qwen4-35B-A3B-Q8_0.gguf") == "draft-dspark"
    assert paired_draft_kind("Qwen4-35B-A3B-DSpark-Q8_0.gguf") == "draft-dspark"
    assert paired_draft_kind("dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf") == "draft-dspark"
    assert paired_draft_kind("dspark-DeepSeek-V4.1-Flash-1214-BF16.gguf") == "draft-dspark"
    assert paired_draft_kind("dflash2-Qwen4-35B-A3B-Q8_0.gguf") == "draft-dflash2"
    assert paired_draft_kind("dflash-Qwen4-35B-A3B-Q8_0.gguf") == "draft-dflash"
    assert paired_draft_kind("dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf") == "draft-dflash"
    assert paired_draft_kind("mtp-Qwen4-35B-A3B-Q8_0.gguf") is None

    assert paired_draft_model("dspark-Qwen4-35B-A3B-Q8_0.gguf") == "qwen4-35b-a3b"
    assert paired_draft_model("Qwen4-35B-A3B-DSpark-Q8_0.gguf") == "qwen4-35b-a3b"
    assert (
        paired_draft_model("dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf")
        == "deepseek-v4.1-flash-1214"
    )
    assert (
        paired_draft_model("dspark-DeepSeek-V4.1-Flash-1214-BF16.gguf")
        == "deepseek-v4.1-flash-1214"
    )
    assert paired_draft_model("dflash2-Qwen4-35B-A3B-Q8_0.gguf") == "qwen4-35b-a3b"
    assert paired_draft_model("dflash-Qwen4-35B-A3B-F16.gguf") == "qwen4-35b-a3b"
    assert (
        paired_draft_model("dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")
        == "muse-glimmer-1.5-30b-int4"
    )
    assert paired_draft_model("dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf") == "muse-glimmer-1.5-30b"


def test_paired_draft_discovery_returns_the_smallest_of_each_kind(tmp_path):
    model = touch(tmp_path / "qwen4" / "UD-Q4_K_M" / QWEN4)
    dflash2 = touch(tmp_path / "qwen4" / "UD-Q4_K_M" / "dflash2-Qwen4-35B-A3B-Q8_0.gguf", 12)
    dflash = touch(tmp_path / "qwen4" / "dflash-Qwen4-35B-A3B-Q4_0.gguf", 4)
    dspark = touch(tmp_path / "qwen4" / "DSpark" / "dspark-Qwen4-35B-A3B-Q8_0.gguf", 10)
    assert paired_drafts(Files(), model, os.path) == sorted([dflash2, dflash, dspark])

    # Official Muse Glimmer root companion and Unsloth root + dflash/ subdirectory companions.
    official = touch(tmp_path / "meta-muse" / "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")
    official_draft = touch(tmp_path / "meta-muse" / "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", 8)
    assert paired_drafts(Files(), official, os.path) == [official_draft]

    unsloth = touch(tmp_path / "uns-muse" / "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf")
    uns_root = touch(tmp_path / "uns-muse" / "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", 8)
    touch(tmp_path / "uns-muse" / "dflash" / "dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf", 12)
    assert paired_drafts(Files(), unsloth, os.path) == [uns_root]

    # DeepSeek-V4.1 Flash 1214: Unsloth publishes Q8_0 at repo root and BF16 in lowercase dspark/.
    dsv41 = touch(
        tmp_path
        / "dsv41"
        / "UD-Q4_K_XL"
        / "DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-00001-of-00003.gguf"
    )
    dsv41_q8 = touch(tmp_path / "dsv41" / "dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf", 10)
    touch(tmp_path / "dsv41" / "dspark" / "dspark-DeepSeek-V4.1-Flash-1214-BF16.gguf", 12)
    assert paired_drafts(Files(), dsv41, os.path) == [dsv41_q8]

    # Drafters belonging to another model are ignored.
    other = touch(tmp_path / "other" / QWEN4)
    touch(tmp_path / "other" / "dspark-Qwen3.6-35B-A3B-Q8_0.gguf", 8)
    assert paired_drafts(Files(), other, os.path) == []


def test_paired_draft_discovery_handles_case_insensitive_and_case_sensitive_dirs(
    tmp_path, monkeypatch
):
    # Case-insensitive volume simulation (Windows / default macOS APFS): querying both dspark/
    # and DSpark/ reaches the same directory; RecordedArtifacts preserves the actual on-disk
    # spelling and paired_drafts returns each companion once.
    repo = tmp_path / "ci_vol"
    model = touch(repo / "UD-Q4_K_XL" / "DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-00001-of-00009.gguf")
    real_upper = touch(repo / "DSpark" / "dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf", 10)
    alias_lower = repo / "dspark"

    orig_is_dir = Path.is_dir

    def fake_is_dir(self: Path) -> bool:
        if self == alias_lower:
            return True
        return orig_is_dir(self)

    monkeypatch.setattr(Path, "is_dir", fake_is_dir)
    assert paired_drafts(Files(), model, os.path) == [real_upper]
    monkeypatch.undo()

    # Windows ntpath deduplication also guards against duplicate case-variant state replies.
    class CaseInsensitiveWindowsState:
        def value(self, name: str, *arguments: object) -> object:
            assert name == "paired_drafts"
            directory = str(arguments[0])
            if directory.lower() == r"c:\models\qwen4\dspark":
                return [[directory + r"\dspark-Qwen4-35B-A3B-Q8_0.gguf", 10]]
            return []

    win_found = paired_drafts(
        CaseInsensitiveWindowsState(),
        r"C:\models\qwen4\UD-Q4_K_M\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
        ntpath,
    )
    assert len(win_found) == 1

    # On case-sensitive volumes, distinct dspark/ and DSpark/ directories are both searched.
    cs_root = tmp_path / "cs_vol"
    cs_a = cs_root / "probe_case"
    cs_b = cs_root / "PROBE_CASE"
    cs_a.mkdir(parents=True)
    if not cs_b.exists():
        cs_model = touch(
            cs_root / "UD-Q4_K_XL" / "DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-00001-of-00009.gguf"
        )
        touch(cs_root / "dspark" / "dspark-DeepSeek-V4.1-Flash-1214-BF16.gguf", 12)
        upper_file = touch(cs_root / "DSpark" / "dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf", 10)
        assert paired_drafts(Files(), cs_model, os.path) == [upper_file]


def test_companion_facts_exclude_lookup_tables_and_count_borrowed_weights_once(tmp_path):
    companion = str(tmp_path / "dspark-Qwen4-35B-A3B-Q8_0.gguf")
    raw_dspark = companion_engine_raw(
        companion, kind="draft-dspark", block_size=8, dense_bytes=4096, lookup_bytes=8192
    )
    host = EngineHost(raw_dspark)
    adapter = LiveArtifacts(LaunchInput("", ()), host=host)
    queried = adapter(Fact("draft_model_facts", ("/bin/server", companion))).value
    assert host.asked == [["/bin/server", "--ssd-model-facts", companion]]

    comp_facts = model_facts_from(queried)
    assert comp_facts.architecture == "dflash"
    assert comp_facts.draft_spec_type == "draft-dspark"
    assert comp_facts.draft_max_tokens == 8
    # Resident counts all companion tensors (4096 + 256 + 8192 + 512), while active excludes
    # GET_ROWS lookup tables (markov_w1.weight and mask_embd.weight).
    assert comp_facts.dense_bytes == 4096 + 256 + 8192 + 512
    assert comp_facts.dense_read_bytes == 4096 + 256

    # DFlash2 excludes selector_predecessor.weight and selector_successor.weight from active reads.
    raw_dflash2 = companion_engine_raw(
        str(tmp_path / "dflash2-Qwen4-35B-A3B-Q8_0.gguf"),
        kind="draft-dflash2",
        block_size=16,
        dense_bytes=4096,
        lookup_bytes=12000,
    )
    df2_facts = facts_from_engine(raw_dflash2)
    assert df2_facts.draft_spec_type == "draft-dflash2"
    assert df2_facts.draft_max_tokens == 15
    assert dense_weights(raw_dflash2).active_bytes == 4096 + 256 + 1024

    # Combining with target adds only companion tensors; borrowed target weights stay counted once.
    # When target omits dense_read_bytes (recorded/catalog facts), combining preserves None instead
    # of substituting dense_bytes (which may include CPU lookup tables) as read traffic.
    target = model_facts_from(
        recorded_facts(*moe_facts("qwen4exp", layers=2, **FLASH_SHAPE), path=str(tmp_path / QWEN4))
    )
    assert target.dense_read_bytes is None
    combined = combine_paired_facts(target, comp_facts)
    assert combined.dense_bytes == target.dense_bytes + comp_facts.dense_bytes
    assert combined.dense_read_bytes is None
    assert sum(combined.cuda_layer_bytes) == sum(target.cuda_layer_bytes) + sum(
        comp_facts.cuda_layer_bytes
    )
    assert combined.draft_layers == 0
    assert combined.draft_max_tokens == 8
    assert combined.draft_spec_type == "draft-dspark"

    target_with_read = replace(target, dense_read_bytes=12345)
    combined_with_read = combine_paired_facts(target_with_read, comp_facts)
    assert combined_with_read.dense_read_bytes == 12345 + (4096 + 256)


def test_deepseek41_dspark_moe_companion_facts_and_launch(tmp_path):
    # DeepSeek-V4.1 DSpark carries resident MoE experts (experts=None from --ssd-model-facts):
    # placement counts the full 128-expert tensors in dense_bytes while active traffic prices
    # top-k (3 / 128) slices through dense_weights().
    dspark_path = str(tmp_path / "dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf")
    exp_bytes = 128 * 1024
    raw = {
        "version": 1,
        "architecture": "dflash",
        "layers": 1,
        "draft_layers": 0,
        "files": [dspark_path],
        "metadata": {
            "general.architecture": "dflash",
            "dflash.block_size": 5,
            "dflash.sample_from_anchor": True,
            "dflash.expert_count": 128,
            "dflash.expert_used_count": 3,
        },
        "tensors": [
            {
                "name": "blk.0.attn_q_a.weight",
                "type": "Q8_0",
                "shape": [64, 32],
                "file": 0,
                "offset": 0,
                "bytes": 2048,
            },
            {
                "name": "blk.0.ffn_gate_exps.weight",
                "type": "MXFP4",
                "shape": [64, 32, 128],
                "file": 0,
                "offset": 2048,
                "bytes": exp_bytes,
            },
            {
                "name": "markov_w1.weight",
                "type": "BF16",
                "shape": [16, 128],
                "file": 0,
                "offset": 2048 + exp_bytes,
                "bytes": 4096,
            },
            {
                "name": "output_norm.weight",
                "type": "F32",
                "shape": [64],
                "file": 0,
                "offset": 2048 + exp_bytes + 4096,
                "bytes": 256,
            },
        ],
        "experts": None,
    }
    comp = facts_from_engine(raw)
    w = dense_weights(raw)
    assert comp.experts is None
    assert comp.draft_spec_type == "draft-dspark"
    assert comp.draft_max_tokens == 5
    assert comp.dense_bytes == 2048 + exp_bytes + 4096 + 256
    assert w.graph_store_bytes == exp_bytes
    assert w.graph_active_bytes == 3 * 1024
    assert w.active_bytes == 2048 + 3 * 1024 + 256
    assert w.placement_bytes == 2048 + exp_bytes + 256

    target = model_facts_from(
        recorded_facts(
            *moe_facts("deepseek41", layers=2, **FLASH_SHAPE),
            path=str(tmp_path / "DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-00001-of-00003.gguf"),
        )
    )
    comp_with_read = replace(comp, dense_read_bytes=w.active_bytes)
    combined_no_read = combine_paired_facts(target, comp_with_read)
    assert combined_no_read.dense_bytes == target.dense_bytes + comp.dense_bytes
    assert combined_no_read.dense_read_bytes is None
    assert sum(combined_no_read.cuda_layer_bytes) == sum(target.cuda_layer_bytes) + sum(
        comp.cuda_layer_bytes
    )
    assert combined_no_read.draft_spec_type == "draft-dspark"
    assert combined_no_read.draft_max_tokens == 5

    combined_with_read = combine_paired_facts(
        replace(target, dense_read_bytes=98765), comp_with_read
    )
    assert combined_with_read.dense_read_bytes == 98765 + w.active_bytes


@linux_launch
def test_deepseek41_auto_discovers_and_selects_dspark(tmp_path):
    inputs, spec, host, adapter, out = strategic(tmp_path)
    repo_dir = tmp_path / "models" / "DeepSeek-V4.1-Flash-1214-GGUF"
    shard_dir = repo_dir / "UD-Q4_K_XL"
    model = touch(shard_dir / "DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-00001-of-00003.gguf")
    dspark_q8 = touch(repo_dir / "dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf", 16)
    dspark_bf16 = touch(repo_dir / "dspark" / "dspark-DeepSeek-V4.1-Flash-1214-BF16.gguf", 18)

    host["model_facts"] = recorded_facts(
        *moe_facts("deepseek41", layers=2, **FLASH_SHAPE), path=model
    )
    host["draft_model_facts"] = {
        dspark_q8: companion_recorded(dspark_q8, kind="draft-dspark", block_size=5),
        dspark_bf16: companion_recorded(dspark_bf16, kind="draft-dspark", block_size=5),
    }
    host["decode_probe"] = {
        dspark_q8: probe([10.0, 10.2, 10.4, 10.6, 10.8, 11.0], draft=1.5),
        dspark_bf16: probe([10.0, 10.5, 11.0, 11.5, 12.0, 12.5], draft=3.0),
    }
    template = tmp_path / "repo" / "engine/models/templates/muse-spark.jinja"
    spec = replace(spec, model=model, template=str(template), settings_file=None)
    result, line, _ = resolved(inputs, spec, adapter, out)
    assert result.code == 0
    argv = list(result.argv)
    start = argv.index("--spec-type")
    assert argv[start : start + 6] == [
        "--spec-type",
        "draft-dspark",
        "--spec-draft-model",
        dspark_q8,
        "--spec-draft-n-max",
        "5",
    ]
    assert any("draft head: loaded;" in note for note in line["strategy"]["notes"])


def test_parallel_drafting_cost_model_charges_one_draft_pass_per_block():
    # 8 rows (n=0..7) with sublinear target dense cost and a 10 ms draft pass.
    rows = (10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0)
    seq = drafting(rows, 10.0, 0.0, 0.0, 2, 0, parallel=False)
    par = drafting(rows, 10.0, 0.0, 0.0, 2, 0, parallel=True)
    # Sequential pays n * 10 ms -> cannot beat 10 ms/tok at any length > 0.
    assert seq.length is None
    # Parallel pays a single 10 ms draft pass once for the whole block -> pays at length 7:
    # (17 + 10) / 8 = 3.375 ms/tok < 10 ms/tok!
    assert par.length == 7
    assert par.costs_ms[par.length - 1] == pytest.approx((17.0 + 10.0) / 8.0)


def qwen4_paired_launch(
    tmp_path,
    companions=(),
    *,
    measured=None,
    also_mtp=False,
    companion_facts=None,
):
    inputs, spec, host, adapter, out = strategic(tmp_path)
    directory = tmp_path / "models" / "Qwen4-35B-A3B-UD-Q4_K_M"
    model = touch(directory / QWEN4)
    host["model_facts"] = recorded_facts(
        *moe_facts("qwen4exp", layers=2, **FLASH_SHAPE), path=model
    )
    facts_by_head: dict[str, object] = {}
    drafters: dict[str, str] = {}
    for item in companions:
        if isinstance(item, tuple):
            name, kind, block_size = item
        else:
            name = item
            kind = paired_draft_kind(name) or "draft-dflash"
            block_size = 8
        path = touch(directory / name, 16)
        drafters[name] = path
        facts_by_head[path] = (
            companion_facts[name]
            if companion_facts and name in companion_facts
            else companion_recorded(path, kind=kind, block_size=block_size)
        )
    mtp_path = None
    if also_mtp:
        mtp_path = touch(tmp_path / "models" / "mtp-Qwen4-35B-A3B-Q4_0.gguf", 8)
        loaded = recorded_facts(*moe_facts("qwen4exp", layers=3, **FLASH_SHAPE), path=model)
        facts_by_head[mtp_path] = dict(loaded, draft_layers=1)
    if facts_by_head:
        host["draft_model_facts"] = facts_by_head
    if measured is not None:
        host["decode_probe"] = measured
    template = tmp_path / "repo" / "engine/models/templates/muse-spark.jinja"
    spec = replace(spec, model=model, template=str(template), settings_file=None)
    return inputs, spec, adapter, out, drafters, mtp_path


@linux_launch
def test_launch_strategy_compares_paired_and_mtp_and_passes_block_bound(tmp_path):
    # DSpark beats MTP on cost -> DSpark wins and launches with its supported block bound (8),
    # even when the all-accepted optimum is shorter (e.g. 5), leaving runtime length to spec_adapt.
    dspark_probe = probe([10.0, 10.2, 10.4, 10.6, 10.8, 11.0, 20.0, 30.0, 40.0], draft=1.5)
    mtp_probe = probe([10.0, 10.6, 11.2, 11.8], draft=2.0)
    inputs, spec, adapter, out, drafters, mtp_path = qwen4_paired_launch(
        tmp_path / "dspark-wins",
        [("dspark-Qwen4-35B-A3B-Q8_0.gguf", "draft-dspark", 8)],
        also_mtp=True,
    )
    dspark = drafters["dspark-Qwen4-35B-A3B-Q8_0.gguf"]
    adapter.host["decode_probe"] = {dspark: dspark_probe, mtp_path: mtp_probe}
    result, line, _ = resolved(inputs, spec, adapter, out)
    assert result.code == 0
    argv = list(result.argv)
    start = argv.index("--spec-type")
    assert argv[start : start + 6] == [
        "--spec-type",
        "draft-dspark",
        "--spec-draft-model",
        dspark,
        "--spec-draft-n-max",
        "8",
    ]
    assert native(out, spec).at("expert.source").value == (spec.model,)
    assert any("draft head: loaded;" in note for note in line["strategy"]["notes"])

    # When the paired drafter's probe fails, strategy falls back to evaluating MTP.
    inputs, spec, adapter, out, drafters, mtp_path = qwen4_paired_launch(
        tmp_path / "fallback-mtp",
        [("dflash2-Qwen4-35B-A3B-Q8_0.gguf", "draft-dflash2", 8)],
        also_mtp=True,
    )
    dflash2 = drafters["dflash2-Qwen4-35B-A3B-Q8_0.gguf"]
    adapter.host["decode_probe"] = {dflash2: "probe failed", mtp_path: PAYS}
    result, line, _ = resolved(inputs, spec, adapter, out)
    assert result.code == 0
    argv = list(result.argv)
    start = argv.index("--spec-type")
    assert argv[start : start + 6] == [
        "--spec-type",
        "draft-mtp",
        "--spec-draft-model",
        mtp_path,
        "--spec-draft-n-max",
        "3",
    ]
    assert native(out, spec).at("expert.source").value == (spec.model, mtp_path)
    assert any("probe failed" in note for note in line["strategy"]["notes"])

    # When both DSpark and DFlash2 exist, strategy chooses by measured cost, not filename order.
    inputs, spec, adapter, out, drafters, _ = qwen4_paired_launch(
        tmp_path / "cost-wins",
        [
            ("dspark-Qwen4-35B-A3B-Q8_0.gguf", "draft-dspark", 8),
            ("dflash2-Qwen4-35B-A3B-Q8_0.gguf", "draft-dflash2", 16),
        ],
    )
    dspark = drafters["dspark-Qwen4-35B-A3B-Q8_0.gguf"]
    dflash2 = drafters["dflash2-Qwen4-35B-A3B-Q8_0.gguf"]
    adapter.host["decode_probe"] = {
        dspark: probe([10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0, 26.0], draft=8.0),
        dflash2: probe([10.0] + [10.2 + 0.2 * i for i in range(15)], draft=1.5),
    }
    result, _, _ = resolved(inputs, spec, adapter, out)
    assert result.code == 0
    argv = list(result.argv)
    start = argv.index("--spec-type")
    assert argv[start : start + 6] == [
        "--spec-type",
        "draft-dflash2",
        "--spec-draft-model",
        dflash2,
        "--spec-draft-n-max",
        "15",
    ]


@linux_launch
@pytest.mark.parametrize("also_mtp", [True, False])
def test_companions_left_to_the_user_get_one_hint(tmp_path, also_mtp):
    # 4 MiB for 12 MiB of experts: no companion is measured, MTP is chosen as before, and one line
    # names the companions and an option that works.
    names = ["dflash2-Qwen4-35B-A3B-Q8_0.gguf", "dspark-Qwen4-35B-A3B-Q8_0.gguf"]
    inputs, spec, adapter, out, drafters, mtp_path = qwen4_paired_launch(
        tmp_path, names, also_mtp=also_mtp
    )
    adapter.host["runtime_facts"] = dict(
        adapter.host["runtime_facts"], available_bytes=1 << 30, gpus=[]
    )
    spec = replace(spec, overrides=(("host.headroom_mib", "1020"),))
    adapter.host["decode_probe"] = {path: "not asked" for path in drafters.values()}
    if mtp_path:
        adapter.host["decode_probe"][mtp_path] = PAYS
    result, line, stderr = resolved(inputs, spec, adapter, out)
    assert result.code == 0
    notes = line["strategy"]["notes"]
    assert sum("left out; memory does not hold all" in note for note in notes) == 2
    assert not any("not asked" in note for note in notes)
    hints = [text for text in stderr.splitlines() if "--draft-model" in text]
    assert len(hints) == 1
    first, second = (drafters[name] for name in names)
    assert f"{first} or {second}" in hints[0] and hints[0].endswith(f"--draft-model {first}")
    assert ("draft-mtp" in result.argv) is also_mtp


@linux_launch
def test_unified_gpu_homing_rejects_spilling_companion_drafter(tmp_path):
    # On a unified GPU (GB10-like) where the plain model fits natively in unified memory
    # (elastic GPU homing), a heavy companion drafter that overflows the unified budget and
    # pushes routed experts onto CPU/SSD must be priced against GPU-homed plain experts and
    # rejected.
    from functools import partial

    from test_decode_profiling import synthetic_row

    from inferssd.launch.prepare import prepare
    from inferssd.launch.typed import resolve_typed
    from inferssd.machine.characteristics import dumps as dump_characteristics
    from inferssd.machine.store import load as load_characteristics

    gib = 1 << 30
    gb10 = load_characteristics(Path(__file__).parent / "fixtures/machine/linux-arm-gb10.json")
    gb10["gpus"][0]["decode_compute"] = [
        synthetic_row("Q8_0", rate=240e9),
        synthetic_row("Q4_K", rate=240e9),
        synthetic_row("MXFP4", rate=240e9),
    ]
    gb10["memory"]["total_bytes"] = 24 * gib
    gb10["gpus"][0]["vram_total_bytes"] = 24 * gib

    inputs, spec, adapter, out, drafters, _ = qwen4_paired_launch(
        tmp_path / "uma-spill",
        [("dflash2-Qwen4-35B-A3B-Q8_0.gguf", "draft-dflash2", 8)],
    )
    dflash2 = drafters["dflash2-Qwen4-35B-A3B-Q8_0.gguf"]
    # Build a target model whose routed experts (~13.4 GiB) + dense (1 GiB) fit inside
    # the 24 GiB - 4 GiB unified headroom = 20 GiB room (unified GPU homing), while a heavy
    # 10 GiB companion overflows unified memory and spills routed experts onto CPU/SSD.
    big_shape = dict(experts=128, used=8, latent=2048, hidden=1024, gate=8, up=8, down=8)
    target_facts = recorded_facts(*moe_facts("qwen4exp", layers=16, **big_shape), path=spec.model)
    target_facts["dense_bytes"] = 1 * gib
    target_facts["dense_read_bytes"] = 1 * gib
    adapter.host["model_facts"] = target_facts
    adapter.host["draft_model_facts"] = {
        dflash2: companion_recorded(
            dflash2, kind="draft-dflash2", block_size=8, dense_bytes=10 * gib, lookup_bytes=0
        )
    }
    adapter.host["machine_characteristics"] = dump_characteristics(gb10)
    adapter.host["model_drive_key"] = gb10["storage"][0]["drive_key"]
    adapter.host["runtime_facts"] = {
        "cpus": [row["id"] for row in gb10["cpu"]["logical"]],
        "gpus": [{"uuid": gb10["gpus"][0]["uuid"], "free_bytes": 24 * gib, "processes": 0}],
        "available_bytes": 24 * gib,
    }
    # Probe for the spilled companion has sink_ms > 0; dense alone looks favorable (4.0 -> 6.8 ms
    # over 8 rows), but losing unified GPU homing pushes routed experts far above plain_ms.
    adapter.host["decode_probe"] = {
        dflash2: probe([4.0, 4.4, 4.8, 5.2, 5.6, 6.0, 6.4, 6.8, 7.2], draft=1.5)
    }
    outputs = []
    result = prepare(
        inputs,
        resolver=partial(
            resolve_typed, spec=spec, platform="linux", directory=str(out), memory=24 * gib
        ),
        observe=adapter,
        emit=outputs.append,
    )
    line = [json.loads(o.text) for o in outputs if o.channel == "stdout"][-1]
    assert result.code == 0 and "--spec-type" not in result.argv and dflash2 not in result.argv
    note = line["strategy"]["notes"][-1]
    assert note.startswith(f"draft head: {dflash2} left out; ")


@linux_launch
def test_draft_model_flag_normalizes_into_user_override_handling(tmp_path):
    measured = probe([10.0, 10.4, 10.8, 11.2, 11.6, 12.0, 12.4, 12.8], draft=2.5)
    # --draft-model off normalizes into --spec-type none via user_speculates().
    inputs, spec, adapter, out, _, _ = qwen4_paired_launch(
        tmp_path / "off",
        [("dflash2-Qwen4-35B-A3B-Q8_0.gguf", "draft-dflash2", 8)],
        measured=measured,
        also_mtp=True,
    )
    result, line, _ = resolved(inputs, replace(spec, draft_model="off"), adapter, out)
    assert result.code == 0
    assert list(result.argv[-2:]) == ["--spec-type", "none"]
    assert "--spec-draft-model" not in result.argv
    assert line["strategy"]["notes"][-1] == "draft head: the user configures speculative decoding"

    # Explicit --draft-model PATH normalizes into --spec-draft-model PATH via user_speculates().
    custom = touch(tmp_path / "custom-dspark.gguf", 16)
    inputs, spec, adapter, out, _, _ = qwen4_paired_launch(
        tmp_path / "explicit",
        [("dflash2-Qwen4-35B-A3B-Q8_0.gguf", "draft-dflash2", 8)],
        measured=NEVER,
        also_mtp=True,
    )
    result, line, _ = resolved(inputs, replace(spec, draft_model=custom), adapter, out)
    assert result.code == 0
    assert "--spec-type" not in result.argv
    assert list(result.argv[-2:]) == ["--spec-draft-model", custom]
    assert line["strategy"]["notes"][-1] == "draft head: the user configures speculative decoding"

    # Missing explicit --draft-model fails clearly.
    inputs, spec, adapter, out, _, _ = qwen4_paired_launch(tmp_path / "missing", (), measured=PAYS)
    with pytest.raises(ValueError, match="missing draft GGUF file"):
        resolved(inputs, replace(spec, draft_model=str(tmp_path / "nope.gguf")), adapter, out)


def test_cli_parsers_expose_draft_model():
    root = argparse.ArgumentParser()
    sub = root.add_subparsers(dest="command")
    typed_command.add_command(sub)
    app_command.add_commands(sub)

    launch_args = root.parse_args(
        [
            "launch",
            "--dry-run",
            "--model",
            "m.gguf",
            "--runtime-policy",
            "p.json",
            "--draft-model",
            "d.gguf",
        ]
    )
    assert launch_args.draft_model == "d.gguf"

    serve_args = root.parse_args(["serve", "--model", "m.gguf", "--draft-model", "off"])
    assert serve_args.draft_model == "off"

    cli_args = root.parse_args(["cli", "--model", "m.gguf", "--draft-model", "dspark.gguf"])
    assert cli_args.draft_model == "dspark.gguf"


def test_breakeven_token_acceptance_accounts_for_prefix_decay():
    # For n=1, per-token acceptance equals mean acceptance; for n >= 2, prefix acceptance
    # E[k | n, p] = sum_{j=1..n} p^j requires a strictly higher per-token match rate p.
    choice = drafting(
        [17.369, 19.922, 24.175, 24.175, 27.111, 27.111],
        4.509,
        24.91,
        32.15,
        40,
        0,
        parallel=True,
    )
    assert choice.breakeven_token_acceptance(1) == pytest.approx(choice.breakeven_acceptance(1))
    for n in range(2, 6):
        mean = choice.breakeven_acceptance(n)
        tok = choice.breakeven_token_acceptance(n)
        assert mean is not None and tok is not None
        if 0.0 < mean < 1.0:
            assert tok > mean
            assert sum(tok**j for j in range(1, n + 1)) / n == pytest.approx(mean, rel=1e-6)
        else:
            assert tok == pytest.approx(mean)
    assert choice.breakeven_token_acceptance(0) is None
    assert choice.breakeven_token_acceptance(6) is None
    # At n=5, mean acceptance 86.2% requires >95% per-token match probability.
    tok5 = choice.breakeven_token_acceptance(5)
    assert tok5 is not None and tok5 > 0.94


@linux_launch
def test_deepseek41_dspark_vram_displacement_rejects_auto_launch_on_24gb_gpu(tmp_path):
    # Regression for a heavy (~7.92 GiB) MoE DSpark companion paired with DeepSeek-V4.1-Flash-1214
    # (~5.31 GiB GPU dense + 103 GiB CPU Engram + 107 GiB routed) on a 24 GB discrete CUDA GPU
    # whose profile omits GPU decode_compute: loading the companion nearly halves the dynamic VRAM
    # expert tier, so automatic selection must price the full resident VRAM footprint and measured
    # CPU-sink cost rather than admitting a net slowdown.
    import copy
    import re
    from functools import partial

    from inferssd.launch.prepare import prepare
    from inferssd.launch.typed import resolve_typed
    from inferssd.machine.characteristics import dumps as dump_characteristics
    from inferssd.machine.store import load as load_characteristics

    gib = 1 << 30
    profile_24g = copy.deepcopy(
        load_characteristics(Path(__file__).parent / "fixtures/machine/linux-x86-rtx5090.json")
    )
    profile_24g["gpus"][0].pop("decode_compute", None)
    profile_24g["gpus"][0]["vram_total_bytes"] = int(23.56 * gib)
    profile_24g["memory"]["total_bytes"] = int(125.72 * gib)

    # Measured decode-probe timings from a 24 GB discrete GPU (dense_ms + CPU-sink ms).
    measured_24g = {
        "version": 1,
        "steps": 8,
        "rows": [
            {"rows": 1, "ms": 110.358, "sink_ms": 92.947, "dense_ms": 17.369},
            {"rows": 2, "ms": 167.355, "sink_ms": 147.449, "dense_ms": 19.922},
            {"rows": 3, "ms": 286.793, "sink_ms": 261.561, "dense_ms": 25.267},
            {"rows": 4, "ms": 356.383, "sink_ms": 332.204, "dense_ms": 24.175},
            {"rows": 5, "ms": 493.011, "sink_ms": 462.945, "dense_ms": 29.021},
            {"rows": 6, "ms": 538.303, "sink_ms": 511.219, "dense_ms": 27.111},
        ],
        "draft": {"ms": 4.509, "sink_ms": 0.0, "dense_ms": 4.509},
        "homes": {"held": 0, "target": 40, "total": 40, "plain_target_fits": False},
    }

    def _run_case(
        case_name: str,
        *,
        vram_gib: float,
        probe_data: dict[str, object],
        extra_sets: tuple[tuple[str, str], ...] = (),
        draft_model: Optional[str] = None,
        with_gpu_compute: bool = False,
    ):
        from test_decode_profiling import synthetic_row

        case_dir = tmp_path / case_name
        inputs, spec, host, adapter, out = strategic(case_dir)
        repo_dir = case_dir / "models" / "DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF"
        model = touch(repo_dir / "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00001-of-00005.gguf")
        dspark = touch(repo_dir / "dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf", 16)

        # Target facts matching DeepSeek-V4.1-Flash-1214 IQ1_M (~7.8 MB/expert, ~112 GiB routed,
        # fits in 125.7 GiB host RAM; 5.31 GiB GPU dense + 103 GiB CPU Engram).
        dsv41_shape = dict(
            experts=384, used=6, latent=5120, hidden=960, gate=MXFP4, up=MXFP4, down=MXFP4
        )
        t_facts = recorded_facts(*moe_facts("deepseek41", layers=40, **dsv41_shape), path=model)
        t_facts["dense_bytes"] = int(108.737 * gib)
        t_facts["dense_read_bytes"] = int(5.313 * gib)
        per_layer_cuda = int(5.313 * gib) // 41
        t_facts["cuda_layer_bytes"] = [per_layer_cuda] * 40 + [
            int(5.313 * gib) - 40 * per_layer_cuda
        ]
        # Companion facts matching 7.92 GiB resident MoE DSpark (only ~1.29 GiB active read).
        c_facts = companion_recorded(
            dspark,
            kind="draft-dspark",
            block_size=5,
            dense_bytes=int(1.289 * gib),
            lookup_bytes=0,
        )
        c_facts["dense_bytes"] = int(7.917 * gib)
        c_facts["dense_read_bytes"] = int(1.289 * gib)
        c_facts["cuda_layer_bytes"] = [int(7.917 * gib) // 3] * 2 + [
            int(7.917 * gib) - 2 * (int(7.917 * gib) // 3)
        ]

        chars = copy.deepcopy(profile_24g)
        chars["gpus"][0]["vram_total_bytes"] = int(vram_gib * gib)
        if with_gpu_compute:
            chars["gpus"][0]["decode_compute"] = [
                synthetic_row("Q8_0"),
                synthetic_row("MXFP4"),
            ]
        host["model_facts"] = t_facts
        host["draft_model_facts"] = {dspark: c_facts}
        host["decode_probe"] = {dspark: probe_data}
        host["machine_characteristics"] = dump_characteristics(chars)
        host["model_drive_key"] = chars["storage"][0]["drive_key"]
        host["runtime_facts"] = {
            "cpus": [row["id"] for row in chars["cpu"]["logical"]],
            "gpus": [
                {
                    "uuid": chars["gpus"][0]["uuid"],
                    "free_bytes": int(vram_gib * gib),
                    "processes": 0,
                }
            ],
            "available_bytes": int(125.72 * gib),
        }
        template = case_dir / "repo" / "engine/models/templates/muse-spark.jinja"
        spec = replace(
            spec,
            model=model,
            template=str(template),
            settings_file=None,
            overrides=extra_sets,
            draft_model=draft_model,
        )
        outputs = []
        result = prepare(
            inputs,
            resolver=partial(
                resolve_typed,
                spec=spec,
                platform="linux",
                directory=str(out),
                memory=int(125.72 * gib),
            ),
            observe=adapter,
            emit=outputs.append,
        )
        line = [json.loads(o.text) for o in outputs if o.channel == "stdout"][-1]
        return result, line, dspark

    def _routed_pair(note: str) -> tuple[float, float]:
        match = re.search(
            r"routed experts ([0-9.]+) ms a token without the head, ([0-9.]+) ms with it", note
        )
        assert match is not None, note
        return float(match.group(1)), float(match.group(2))

    # 1. Auto, zero, and positive byte-capped VRAM budgets behave consistently both without and
    # with profiled GPU decode_compute rows.
    for tag, with_gpu in (("no-gpu-compute", False), ("with-gpu-compute", True)):
        # 1a. Default auto budget on 24 GB rejects DSpark and prices VRAM displacement.
        res_def, line_def, dspark_def = _run_case(
            f"default-24g-{tag}",
            vram_gib=23.56,
            probe_data=measured_24g,
            with_gpu_compute=with_gpu,
        )
        assert res_def.code == 0
        assert "--spec-type" not in res_def.argv and dspark_def not in res_def.argv
        note_def = line_def["strategy"]["notes"][-1]
        assert note_def.startswith(f"draft head: {dspark_def} left out; ")
        plain_auto, head_auto = _routed_pair(note_def)
        assert head_auto > plain_auto + 4.0, (tag, plain_auto, head_auto)

        # 1b. Zero budget (reproducible CPU-sink config) also rejects DSpark with equal routed ms.
        res_num, line_num, dspark_num = _run_case(
            f"numeric-24g-{tag}",
            vram_gib=23.56,
            probe_data=measured_24g,
            extra_sets=(("vram.budget", "0"),),
            with_gpu_compute=with_gpu,
        )
        assert res_num.code == 0
        assert "--spec-type" not in res_num.argv and dspark_num not in res_num.argv
        note_num = line_num["strategy"]["notes"][-1]
        assert note_num.startswith(f"draft head: {dspark_num} left out; ")
        plain_zero, head_zero = _routed_pair(note_num)
        assert plain_zero == pytest.approx(head_zero, abs=0.05)
        assert plain_zero > head_auto + 20.0, (tag, plain_zero, head_auto)

        # 1c. Explicit 1 GiB byte cap (below both 18.25 GiB plain and 10.33 GiB loaded room)
        # caps both sides equally in bytes (not MiB), eliminating VRAM displacement.
        res_cap, line_cap, dspark_cap = _run_case(
            f"cap-1g-{tag}",
            vram_gib=23.56,
            probe_data=measured_24g,
            extra_sets=(("vram.budget", str(1 * gib)),),
            with_gpu_compute=with_gpu,
        )
        assert res_cap.code == 0
        note_cap = line_cap["strategy"]["notes"][-1]
        plain_cap, head_cap = _routed_pair(note_cap)
        assert plain_cap == pytest.approx(head_cap, abs=0.05)
        assert plain_auto + 15.0 < plain_cap < plain_zero - 10.0, (
            tag,
            plain_auto,
            plain_cap,
            plain_zero,
        )
        assert "--spec-type" in res_cap.argv and dspark_cap in res_cap.argv
        assert note_cap.startswith("draft head: loaded;")

        # 1d. Explicit vram.reserve_mib reduces free VRAM available to both launches.
        res_res, line_res, dspark_res = _run_case(
            f"reserve-4g-{tag}",
            vram_gib=23.56,
            probe_data=measured_24g,
            extra_sets=(("vram.reserve_mib", "4096"),),
            with_gpu_compute=with_gpu,
        )
        assert res_res.code == 0
        assert "--spec-type" not in res_res.argv and dspark_res not in res_res.argv
        plain_res, head_res = _routed_pair(line_res["strategy"]["notes"][-1])
        assert plain_res > plain_auto + 1.0 and head_res > head_auto + 1.0

    # 2. Explicit --draft-model still keeps paired drafting available on user demand.
    explicit_path = touch(tmp_path / "explicit-dspark.gguf", 16)
    res_exp, line_exp, _ = _run_case(
        "explicit-24g",
        vram_gib=23.56,
        probe_data=measured_24g,
        draft_model=explicit_path,
    )
    assert res_exp.code == 0
    assert "--spec-draft-model" in res_exp.argv and explicit_path in res_exp.argv
    assert (
        line_exp["strategy"]["notes"][-1] == "draft head: the user configures speculative decoding"
    )

    # 3. Ample VRAM (80 GiB) with fast routed experts still automatically admits DSpark.
    measured_80g = {
        "version": 1,
        "steps": 8,
        "rows": [
            {"rows": i + 1, "ms": d + 32.0 * (i + 1), "sink_ms": 32.0 * (i + 1), "dense_ms": d}
            for i, d in enumerate((14.0, 14.8, 15.6, 16.4, 17.2, 18.0))
        ],
        "draft": {"ms": 3.5, "sink_ms": 0.0, "dense_ms": 3.5},
        "homes": {"held": 0, "target": 40, "total": 40, "plain_target_fits": False},
    }
    res_80g, line_80g, dspark_80g = _run_case("admit-80g", vram_gib=80.0, probe_data=measured_80g)
    assert res_80g.code == 0
    assert "--spec-type" in res_80g.argv and "draft-dspark" in res_80g.argv
    assert dspark_80g in res_80g.argv
    assert any("draft head: loaded;" in note for note in line_80g["strategy"]["notes"])


@linux_launch
def test_deepseek41_dspark_constrained_unified_memory_and_probe_reuse(tmp_path):
    # Regression for DeepSeek-V4.1-Flash-1214 UD-Q4_K_XL (~7.88 GiB GPU dense + 195 GiB CPU Engram
    # + 288.8 GiB routed) with both discovered companions (Q8_0 ~7.42 GiB at repo root and BF16
    # ~7.92 GiB in dspark/) on a unified-memory CUDA host (GB10, 4 GiB host.headroom_mib):
    # - Infeasible automatic candidates whose resident GPU weights exceed usable unified room
    #   must be skipped BEFORE launching a target decode probe (zero wasted target loads).
    # - BF16 is never probed: Q8_0 is the same companion and smaller.
    # - While memory does not hold every routed expert (up to 128 GiB here) no companion is probed
    #   or loaded: its weights would take the expert cache that prompts reuse. The launch's memory
    #   limits count, and the drive needs no measurement.
    # - With memory for every expert (600 GiB), launch 1 probes and caches Q8_0, and launch 2 reuses
    #   the kept measurement with zero decode_probe calls.
    # - Explicit --draft-model remains available without triggering automatic probes.
    # - Constrained discrete VRAM also skips infeasible companions before probing.
    import copy
    from functools import partial

    from inferssd.launch.prepare import prepare
    from inferssd.launch.typed import resolve_typed
    from inferssd.launch.types import Reply
    from inferssd.machine.characteristics import dumps as dump_characteristics
    from inferssd.machine.store import load as load_characteristics

    gib = 1 << 30
    mib = 1 << 20
    gb10_base = load_characteristics(Path(__file__).parent / "fixtures/machine/linux-arm-gb10.json")
    rtx_base = load_characteristics(
        Path(__file__).parent / "fixtures/machine/linux-x86-rtx5090.json"
    )

    repo_dir = tmp_path / "models" / "DeepSeek-V4.1-Flash-1214-GGUF"
    shard_dir = repo_dir / "UD-Q4_K_XL"
    model = touch(shard_dir / "DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-00001-of-00009.gguf")
    dspark_q8 = touch(repo_dir / "dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf", 16)
    dspark_bf16 = touch(repo_dir / "dspark" / "dspark-DeepSeek-V4.1-Flash-1214-BF16.gguf", 18)

    dsv41_shape = dict(
        experts=384, used=6, latent=5120, hidden=2304, gate=MXFP4, up=MXFP4, down=MXFP4
    )
    t_facts = recorded_facts(*moe_facts("deepseek41", layers=40, **dsv41_shape), path=model)
    # 7.88 GiB GPU dense weights (40 blocks + output) plus 195 GiB CPU Engram/embedding tables.
    gpu_dense_bytes = 8070 * mib
    t_facts["dense_bytes"] = gpu_dense_bytes + 195 * gib
    t_facts["dense_read_bytes"] = gpu_dense_bytes
    t_facts["cuda_layer_bytes"] = [184 * mib] * 40 + [gpu_dense_bytes - 40 * 184 * mib]

    q8_facts = companion_recorded(
        dspark_q8,
        kind="draft-dspark",
        block_size=5,
        dense_bytes=7602 * mib,
        lookup_bytes=0,
    )
    q8_facts["dense_read_bytes"] = 1300 * mib
    q8_facts["cuda_layer_bytes"] = [7602 * mib, 0]

    bf16_facts = companion_recorded(
        dspark_bf16,
        kind="draft-dspark",
        block_size=5,
        dense_bytes=8107 * mib,
        lookup_bytes=0,
    )
    bf16_facts["dense_read_bytes"] = 1400 * mib
    bf16_facts["cuda_layer_bytes"] = [8107 * mib, 0]

    fast_probe = {
        "version": 1,
        "steps": 8,
        "rows": [
            {"rows": i + 1, "ms": d + 8.0 * (i + 1), "sink_ms": 8.0 * (i + 1), "dense_ms": d}
            for i, d in enumerate((80.0, 82.0, 84.0, 86.0, 88.0, 90.0))
        ],
        "draft": {"ms": 4.0, "sink_ms": 0.0, "dense_ms": 4.0},
        "homes": {"held": 0, "target": 40, "total": 40, "plain_target_fits": False},
    }
    slow_probe = {
        "version": 1,
        "steps": 8,
        "rows": [
            {"rows": i + 1, "ms": d + 8.0 * (i + 1), "sink_ms": 8.0 * (i + 1), "dense_ms": d}
            for i, d in enumerate((80.0, 85.0, 90.0, 95.0, 100.0, 105.0))
        ],
        "draft": {"ms": 8.0, "sink_ms": 0.0, "dense_ms": 8.0},
        "homes": {"held": 0, "target": 40, "total": 40, "plain_target_fits": False},
    }

    base_inputs, base_spec, base_host, base_adapter, _ = strategic(tmp_path / "uma-env")

    printed: list[str] = []  # what the last launch wrote to the terminal

    def _run_unified(
        case_name: str,
        *,
        available_gib: float,
        memory_gib: float,
        cached_steps: Optional[dict[tuple[object, ...], object]] = None,
        draft_model: Optional[str] = None,
        run_dir_name: str = "run",
        drive_key: Optional[str] = None,
        target: Optional[dict[str, object]] = None,
        overrides: tuple[tuple[str, str], ...] = (),
    ):
        from inferssd.engine import decode_steps

        out = tmp_path / f"{case_name}-{run_dir_name}"
        out.mkdir(exist_ok=True)
        machine = copy.deepcopy(gb10_base)
        machine["memory"]["total_bytes"] = max(int(available_gib * gib), 128 * gib)
        machine["gpus"][0]["vram_total_bytes"] = machine["memory"]["total_bytes"]

        base_host["model_facts"] = copy.deepcopy(target or t_facts)
        base_host["draft_model_facts"] = {
            dspark_q8: copy.deepcopy(q8_facts),
            dspark_bf16: copy.deepcopy(bf16_facts),
        }
        base_host["machine_characteristics"] = dump_characteristics(machine)
        base_host["model_drive_key"] = drive_key or machine["storage"][0]["drive_key"]
        base_host["runtime_facts"] = {
            "cpus": [row["id"] for row in machine["cpu"]["logical"]],
            "gpus": [{"uuid": machine["gpus"][0]["uuid"], "free_bytes": None, "processes": 0}],
            "available_bytes": int(available_gib * gib),
        }
        base_host["decode_probe"] = {dspark_q8: fast_probe, dspark_bf16: slow_probe}

        store: dict[tuple[object, ...], object] = {} if cached_steps is None else cached_steps
        probed_heads: list[str] = []

        def _cache_key(arguments: tuple[str, ...]) -> tuple[object, ...]:
            req = decode_steps.Request.parse(arguments)
            return (
                req.characteristics_sha256,
                req.settings_sha256,
                req.head,
                req.model,
                tuple(req.stable_arguments()),
            )

        def observe(fact):
            if fact.name == "decode_steps":
                return Reply(store.get(_cache_key(fact.arguments)))
            if fact.name == "decode_probe":
                head = fact.arguments[2]
                probed_heads.append(head)
                reply = base_adapter(fact)
                store[_cache_key(fact.arguments)] = reply.value
                return reply
            return base_adapter(fact)

        spec = replace(
            base_spec,
            model=model,
            settings_file=None,
            strategy=True,
            draft_model=draft_model,
            overrides=overrides,
        )
        outputs = []
        result = prepare(
            replace(base_inputs, profile=""),
            resolver=partial(
                resolve_typed,
                spec=spec,
                platform="linux",
                directory=str(out),
                memory=int(memory_gib * gib),
            ),
            observe=observe,
            emit=outputs.append,
        )
        line = [json.loads(o.text) for o in outputs if o.channel == "stdout"][-1]
        printed[:] = [o.text for o in outputs if o.channel == "stderr"]
        return result, line, probed_heads, store

    # 1. Constrained unified memory (18 GiB available, 4 GiB headroom -> 14 GiB room):
    # plain target (7.88 GiB) fits, neither Q8_0 (15.30 GiB) nor BF16 (15.80 GiB) fits.
    # Two consecutive default launches must skip both BEFORE probing (zero decode_probe calls).
    cache_tight: dict[tuple[object, ...], object] = {}
    for run_idx in (1, 2):
        res, line, probed, _ = _run_unified(
            "uma-tight",
            available_gib=18.0,
            memory_gib=18.0,
            cached_steps=cache_tight,
            run_dir_name=f"run-{run_idx}",
        )
        assert res.code == 0
        assert probed == []
        assert "--spec-type" not in res.argv
        assert dspark_q8 not in res.argv and dspark_bf16 not in res.argv
        notes = line["strategy"]["notes"]
        assert any(
            f"draft head: {dspark_q8} left out; resident weights" in n
            and "exceed available unified memory" in n
            for n in notes
        )

    # 2. Unified memory that holds Q8_0 but not the experts, barely (19.6 GiB) and as on a
    # 128 GiB DGX Spark: it is left out without a probe.
    for name, gib_mid in (("uma-only-q8-fits", 19.6), ("uma-spark", 120.0)):
        res_mid, line_mid, probed_mid, _ = _run_unified(
            name, available_gib=gib_mid, memory_gib=gib_mid
        )
        assert res_mid.code == 0
        assert probed_mid == []
        assert "--spec-type" not in res_mid.argv
        assert any(
            f"draft head: {dspark_q8} left out; memory does not hold all of the model's" in n
            and "(7.42 GiB)" in n
            for n in line_mid["strategy"]["notes"]
        )
        # The terminal says once how to use it.
        assert sum(text.endswith(f"--draft-model {dspark_q8}\n") for text in printed) == 1

    # The same without a measurement of the model's drive, which leaves no speed estimate.
    res_key, line_key, probed_key, _ = _run_unified(
        "uma-unmeasured-drive", available_gib=120.0, memory_gib=120.0, drive_key="not-profiled"
    )
    assert res_key.code == 0
    assert probed_key == []
    assert "--spec-type" not in res_key.argv
    assert any("left out; memory does not hold all" in n for n in line_key["strategy"]["notes"])

    # A smaller model (105 GiB of experts) that fits in 140 GiB, but not beside a larger host
    # margin. In 124 GiB it fits on the GPU alone, as the host cache pads its slots, unless the
    # launch caps the GPU's experts.
    small = recorded_facts(
        *moe_facts("deepseek41", layers=40, **dict(dsv41_shape, hidden=896)), path=model
    )
    for name in ("dense_bytes", "dense_read_bytes", "cuda_layer_bytes"):
        small[name] = t_facts[name]
    for available, limit, loads in (
        (140.0, None, True),
        (140.0, ("host.headroom_mib", "32768"), False),
        (120.0, ("host.headroom_mib", "16384"), False),
        (124.0, None, True),
        (124.0, ("vram.budget", "0"), False),
        (124.0, ("vram.budget", "1048576"), False),
    ):
        res_small, _, probed_small, _ = _run_unified(
            f"uma-small-{int(available)}-{'-'.join(limit or ())}",
            available_gib=available,
            memory_gib=available,
            target=small,
            overrides=(limit,) if limit else (),
        )
        assert res_small.code == 0
        assert probed_small == ([dspark_q8] if loads else [])
        assert ("--spec-type" in res_small.argv) is loads
        assert sum("--draft-model" in text for text in printed) == (0 if loads else 1)

    # 3. Unified memory for every expert across two consecutive default launches:
    # launch 1 probes and caches Q8_0; launch 2 reuses it with zero probes.
    # Also proves no failure cache was persisted from case 1 when available memory rises.
    res_full1, line_full1, probed_full1, shared_cache = _run_unified(
        "uma-full",
        available_gib=600.0,
        memory_gib=600.0,
        cached_steps=cache_tight,
        run_dir_name="run-1",
    )
    assert res_full1.code == 0
    assert probed_full1 == [dspark_q8]
    assert "--spec-type" in res_full1.argv and dspark_q8 in res_full1.argv
    assert not any("--draft-model" in text for text in printed)

    res_full2, line_full2, probed_full2, _ = _run_unified(
        "uma-full",
        available_gib=600.0,
        memory_gib=600.0,
        cached_steps=shared_cache,
        run_dir_name="run-2",
    )
    assert res_full2.code == 0
    assert probed_full2 == []
    assert "--spec-type" in res_full2.argv and dspark_q8 in res_full2.argv
    assert line_full2["strategy"]["chosen"] == line_full1["strategy"]["chosen"]

    # 4. Explicit --draft-model stays available even under constrained unified memory.
    res_exp, line_exp, probed_exp, _ = _run_unified(
        "uma-explicit",
        available_gib=18.0,
        memory_gib=18.0,
        draft_model=dspark_q8,
    )
    assert res_exp.code == 0
    assert probed_exp == []
    assert "--spec-draft-model" in res_exp.argv and dspark_q8 in res_exp.argv
    assert (
        line_exp["strategy"]["notes"][-1] == "draft head: the user configures speculative decoding"
    )

    # 5. Constrained discrete VRAM (14.5 GiB free) also skips infeasible pairs before probing.
    case_dir = tmp_path / "discrete-tight"
    inputs_d, spec_d, host_d, adapter_d, out_d = strategic(case_dir)
    machine_d = copy.deepcopy(rtx_base)
    machine_d["gpus"][0]["vram_total_bytes"] = 16 * gib
    host_d["model_facts"] = copy.deepcopy(t_facts)
    host_d["draft_model_facts"] = {
        dspark_q8: copy.deepcopy(q8_facts),
        dspark_bf16: copy.deepcopy(bf16_facts),
    }
    host_d["machine_characteristics"] = dump_characteristics(machine_d)
    host_d["model_drive_key"] = machine_d["storage"][0]["drive_key"]
    host_d["runtime_facts"] = {
        "cpus": [row["id"] for row in machine_d["cpu"]["logical"]],
        "gpus": [
            {
                "uuid": machine_d["gpus"][0]["uuid"],
                "free_bytes": int(14.5 * gib),
                "processes": 0,
            }
        ],
        "available_bytes": 128 * gib,
    }
    probed_d: list[str] = []

    def observe_d(fact):
        if fact.name == "decode_probe":
            probed_d.append(fact.arguments[2])
        return adapter_d(fact)

    outputs_d = []
    res_d = prepare(
        replace(inputs_d, profile=""),
        resolver=partial(
            resolve_typed,
            spec=replace(spec_d, model=model, settings_file=None, strategy=True),
            platform="linux",
            directory=str(out_d),
            memory=128 * gib,
        ),
        observe=observe_d,
        emit=outputs_d.append,
    )
    assert res_d.code == 0
    assert probed_d == []
    assert "--spec-type" not in res_d.argv
    line_d = [json.loads(o.text) for o in outputs_d if o.channel == "stdout"][-1]
    assert any(
        f"draft head: {dspark_q8} left out; resident weights" in n and "exceed available VRAM" in n
        for n in line_d["strategy"]["notes"]
    )


@linux_launch
def test_deepseek41_catalog_replay_identical_with_and_without_dense_read_bytes(tmp_path):
    # Regression for recorded/catalog target facts that omit optional dense_read_bytes (such as
    # DeepSeek-V4.1-Flash-1214 with ~203 GiB dense_bytes including CPU Engram/embedding tables,
    # ~7.88 GiB cuda_layer_bytes, and dense_read_bytes=None): pre-probe admission and selection
    # must behave identically whether dense_read_bytes is omitted or supplied.
    import copy
    from functools import partial

    from inferssd.app.catalog import MODELS
    from inferssd.launch.prepare import prepare
    from inferssd.launch.typed import resolve_typed
    from inferssd.machine.characteristics import dumps as dump_characteristics
    from inferssd.machine.store import load as load_characteristics
    from inferssd.strategy.inputs import model_facts_json

    gib = 1 << 30
    mib = 1 << 20
    entry = next(m for m in MODELS if m.repo == "unsloth/DeepSeek-V4.1-Flash-1214-GGUF")
    assert entry.facts.dense_read_bytes is None
    assert sum(entry.facts.cuda_layer_bytes) < 9 * gib
    assert entry.facts.dense_bytes > 200 * gib

    gb10 = load_characteristics(Path(__file__).parent / "fixtures/machine/linux-arm-gb10.json")
    repo_dir = tmp_path / "models" / "DeepSeek-V4.1-Flash-1214-GGUF"
    shard_dir = repo_dir / "UD-Q4_K_XL"
    model = touch(shard_dir / "DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-00001-of-00009.gguf")
    dspark_q8 = touch(repo_dir / "dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf", 16)
    dspark_bf16 = touch(repo_dir / "dspark" / "dspark-DeepSeek-V4.1-Flash-1214-BF16.gguf", 18)

    q8_facts = companion_recorded(
        dspark_q8, kind="draft-dspark", block_size=5, dense_bytes=7602 * mib, lookup_bytes=0
    )
    q8_facts["dense_read_bytes"] = 1300 * mib
    q8_facts["cuda_layer_bytes"] = [7602 * mib, 0]

    bf16_facts = companion_recorded(
        dspark_bf16, kind="draft-dspark", block_size=5, dense_bytes=8107 * mib, lookup_bytes=0
    )
    bf16_facts["dense_read_bytes"] = 1400 * mib
    bf16_facts["cuda_layer_bytes"] = [8107 * mib, 0]

    fast_probe = {
        "version": 1,
        "steps": 8,
        "rows": [
            {"rows": i + 1, "ms": d + 8.0 * (i + 1), "sink_ms": 8.0 * (i + 1), "dense_ms": d}
            for i, d in enumerate((80.0, 82.0, 84.0, 86.0, 88.0, 90.0))
        ],
        "draft": {"ms": 4.0, "sink_ms": 0.0, "dense_ms": 4.0},
        "homes": {"held": 0, "target": 40, "total": 40, "plain_target_fits": False},
    }
    slow_probe = {
        "version": 1,
        "steps": 8,
        "rows": [
            {"rows": i + 1, "ms": d + 8.0 * (i + 1), "sink_ms": 8.0 * (i + 1), "dense_ms": d}
            for i, d in enumerate((80.0, 85.0, 90.0, 95.0, 100.0, 105.0))
        ],
        "draft": {"ms": 8.0, "sink_ms": 0.0, "dense_ms": 8.0},
        "homes": {"held": 0, "target": 40, "total": 40, "plain_target_fits": False},
    }

    def _run_catalog(case_name: str, *, include_read: bool, available_gib: float):
        inputs, spec, host, adapter, out = strategic(tmp_path / case_name)
        machine = copy.deepcopy(gb10)
        machine["memory"]["total_bytes"] = max(int(available_gib * gib), 128 * gib)
        machine["gpus"][0]["vram_total_bytes"] = machine["memory"]["total_bytes"]

        catalog_facts = model_facts_json(entry.facts)
        catalog_facts["paths"] = [model]
        if include_read:
            catalog_facts["dense_read_bytes"] = entry.dense_read_bytes
        else:
            catalog_facts.pop("dense_read_bytes", None)

        host["model_facts"] = catalog_facts
        host["draft_model_facts"] = {
            dspark_q8: copy.deepcopy(q8_facts),
            dspark_bf16: copy.deepcopy(bf16_facts),
        }
        host["machine_characteristics"] = dump_characteristics(machine)
        host["model_drive_key"] = machine["storage"][0]["drive_key"]
        host["runtime_facts"] = {
            "cpus": [row["id"] for row in machine["cpu"]["logical"]],
            "gpus": [{"uuid": machine["gpus"][0]["uuid"], "free_bytes": None, "processes": 0}],
            "available_bytes": int(available_gib * gib),
        }
        host["decode_probe"] = {dspark_q8: fast_probe, dspark_bf16: slow_probe}

        probed: list[str] = []

        def observe(fact):
            if fact.name == "decode_probe":
                probed.append(fact.arguments[2])
            return adapter(fact)

        outputs = []
        result = prepare(
            replace(inputs, profile=""),
            resolver=partial(
                resolve_typed,
                spec=replace(spec, model=model, settings_file=None, strategy=True),
                platform="linux",
                directory=str(out),
                memory=int(available_gib * gib),
            ),
            observe=observe,
            emit=outputs.append,
        )
        line = [json.loads(o.text) for o in outputs if o.channel == "stdout"][-1]
        return result, line, probed

    # Unified memory for every expert: both catalog replays probe and select
    # Q8_0 identically whether dense_read_bytes is omitted or supplied.
    res_omitted, line_omitted, probed_omitted = _run_catalog(
        "catalog-600g-omitted", include_read=False, available_gib=600.0
    )
    res_supplied, line_supplied, probed_supplied = _run_catalog(
        "catalog-600g-supplied", include_read=True, available_gib=600.0
    )
    assert res_omitted.code == 0 and res_supplied.code == 0
    assert probed_omitted == [dspark_q8]
    assert probed_supplied == [dspark_q8]
    assert "--spec-type" in res_omitted.argv and dspark_q8 in res_omitted.argv
    assert "--spec-type" in res_supplied.argv and dspark_q8 in res_supplied.argv
    assert line_omitted["strategy"]["chosen"] == line_supplied["strategy"]["chosen"]
    assert line_omitted["strategy"]["notes"] == line_supplied["strategy"]["notes"]

    # 18 GiB constrained unified memory (14 GiB usable): both skip pre-probe using the ~15.3 GiB
    # GPU placement footprint rather than the ~204 GiB total dense_bytes including CPU Engram.
    res_tight_o, line_tight_o, probed_tight_o = _run_catalog(
        "catalog-18g-omitted", include_read=False, available_gib=18.0
    )
    res_tight_s, line_tight_s, probed_tight_s = _run_catalog(
        "catalog-18g-supplied", include_read=True, available_gib=18.0
    )
    assert res_tight_o.code == 0 and res_tight_s.code == 0
    assert probed_tight_o == [] and probed_tight_s == []
    assert line_tight_o["strategy"]["notes"] == line_tight_s["strategy"]["notes"]
    assert any(
        f"draft head: {dspark_q8} left out; resident weights (15.31 GiB)" in n
        for n in line_tight_o["strategy"]["notes"]
    )
