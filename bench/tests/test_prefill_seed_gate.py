# SPDX-License-Identifier: Apache-2.0

import io
import json
from pathlib import Path
import sys
import urllib.request

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "device"))
from prefill_seed_gate import LIMITS, early_allocations, evaluate
from prefill_seed_regression import cases, completion, phases


@pytest.fixture
def receipt():
    arms = {}
    for rows in (8, 16, 32):
        sides = ["off-first", "on-first", "off-reverse", "on-reverse"]
        if rows != 8:
            sides += ["fixed-off", "fixed-on"]
        for side in sides:
            enabled = "on" in side
            active = enabled and rows == 32
            slots, logical, charged, cap, amortized = (64, 1 << 25, 1 << 26, 1 << 28, 1) if active else (0, 0, 0, 0, 0)
            targets = [list(range(16)) for _ in range(3)]
            arms[f"pp{rows}-{side}"] = {
                "context": 262144, "prompt": list(range(rows)), "decode_slots": [256] * 3, "first_group_rows": rows,
                "page_accounting": [[rows, slots, logical, charged, cap, amortized]] if active else [],
                "early_allocations": [[logical, slots]] if active else [],
                "reuse": [[3, logical, logical, 1 << 30]] if active else [],
                "fixed_targets": targets if side.startswith("fixed-") else None,
                "requests": [{"ttft": 1.0, "postfirst": 1.2, "wall": 2.2, "tokens": tokens,
                              "phases": {"prefill": {"read_bytes": 700_000_000}, "decode": {"read_bytes": 10_000_000}}}
                             for tokens in targets],
            }
    return {"arms": arms}


def check(receipt):
    return evaluate(receipt, context=262144, budget=1 << 30)


def test_passes_complete_pair_and_allows_small_jitter(receipt):
    request = receipt["arms"]["pp16-fixed-on"]["requests"][2]
    request.update(postfirst=1.232, wall=2.232)
    assert check(receipt)["passed"]


def test_natural_eight_row_latency_and_io_are_gated_in_both_orders(receipt):
    for side in ("on-first", "on-reverse"):
        for request in receipt["arms"][f"pp8-{side}"]["requests"]:
            for metric in ("ttft", "postfirst", "wall"):
                request[metric] *= 100
            request["phases"]["prefill"]["read_bytes"] *= 10
    result = check(receipt)
    assert not result["passed"]
    failures = [row for row in result["failures"] if row["scenario"] == "8 natural"]
    assert {(row["request"], row["metric"]) for row in failures} == {
        (index, metric) for index in (1, 2, 3) for metric in ("ttft", "wall", "postfirst", "prefill_bytes")}
    measurements = [row for row in result["measurements"] if row["scenario"] == "8 natural"]
    assert {(row["request"], row["metric"]) for row in measurements} == {
        (index, metric) for index in (1, 2, 3) for metric in LIMITS}
    assert all(len(row["paired"]) == 2 for row in measurements)


def test_natural_third_request_regression_is_not_hidden_by_second_request(receipt):
    for side in ("on-first", "on-reverse"):
        rows = receipt["arms"][f"pp16-{side}"]["requests"]
        rows[1].update(ttft=0.5, postfirst=0.2, wall=0.7)
        rows[2].update(postfirst=2.3, wall=3.3)
    result = check(receipt)
    assert not result["passed"]
    assert any(x["scenario"] == "16 natural" and x["request"] == 3 and x["metric"] == "postfirst"
               for x in result["failures"])


def test_repeated_matched_reuse_ttft_regression_is_gated(receipt):
    for side, increase in (("on-first", 0.071), ("on-reverse", 0.086)):
        receipt["arms"][f"pp32-{side}"]["requests"][1].update(ttft=1.0 + increase, wall=2.2 + increase)
    result = check(receipt)
    assert not result["passed"]
    failure, = result["failures"]
    assert (failure["scenario"], failure["request"], failure["metric"], failure["limit"]) == (
        "32 natural", 2, "ttft", 1.05)
    assert failure["matched_reuse_ttft"]


def test_tighter_reuse_ttft_gate_leaves_one_order_and_changed_history_to_existing_limits(receipt):
    arms = receipt["arms"]
    arms["pp32-on-first"]["requests"][1].update(ttft=1.08, wall=2.28)
    assert check(receipt)["passed"]
    arms["pp32-on-reverse"]["requests"][1].update(ttft=1.08, wall=2.28)
    arms["pp32-on-reverse"]["requests"][0]["tokens"] = [42] * 16
    assert check(receipt)["passed"]


@pytest.mark.parametrize("rows", (8, 16))
def test_tighter_reuse_ttft_gate_leaves_ineligible_cases_to_existing_limits(receipt, rows):
    for side in ("on-first", "on-reverse"):
        receipt["arms"][f"pp{rows}-{side}"]["requests"][1].update(ttft=1.08, wall=2.28)
    assert check(receipt)["passed"]


def test_one_order_can_be_explained_only_by_reproducing_the_full_natural_history(receipt):
    arms = receipt["arms"]
    for side in ("on-first", "on-reverse", "off-reverse"):
        arms[f"pp16-{side}"]["requests"][1].update(tokens=[103] * 16, postfirst=2.3, wall=3.3)
    result = check(receipt)
    assert result["passed"]
    assert any(row.get("baseline_reproduced_trajectory") for row in result["measurements"])
    arms["pp16-off-reverse"]["requests"][0]["tokens"] = [42] * 16
    assert not check(receipt)["passed"]


def test_fixed_output_io_and_content_are_gated(receipt):
    request = receipt["arms"]["pp32-fixed-on"]["requests"][0]
    request["phases"]["prefill"]["read_bytes"] *= 1.19
    request["tokens"] = [34] * 16
    result = check(receipt)
    assert not result["passed"]
    assert any(x.get("metric") == "prefill_bytes" for x in result["failures"])
    assert any("decode tokens differed" in x.get("error", "") for x in result["failures"])


def test_split_prompt_validates_first_group_and_page_budget_independently(receipt):
    arm = receipt["arms"]["pp32-on-first"]
    trace = [b'{"ev":"ssd.place.layer","decode":false,"read_bytes":19}',
             b'{"ev":"ssd.prefill.layer","layer":0,"n_tokens":28}',
             b'{"ev":"ssd.prefill.layer","layer":1,"n_tokens":28}',
             b'{"ev":"ssd.prefill.layer","layer":0,"n_tokens":4}',
             b'{"ev":"ssd.prefill.layer","layer":1,"n_tokens":4}',
             b'{"ev":"ssd.place.layer","decode":true,"read_bytes":5}']
    _, arm["first_group_rows"] = phases(trace)
    assert arm["first_group_rows"] == 28
    budget = 3 << 30
    arm["page_accounting"] = [[28, 512, budget, budget, budget, 1]]
    arm["early_allocations"] = [[budget, 512]]
    assert evaluate(receipt, context=262144, budget=budget)["passed"]

    arm["page_accounting"][0][0] = 32
    result = evaluate(receipt, context=262144, budget=budget)
    assert {row["error"] for row in result["failures"]} == {
        "prefill pool rows differed from the first measured group"}


def test_allocation_slots_and_bytes_match_independent_log(receipt):
    arm = receipt["arms"]["pp32-on-first"]
    arm["early_allocations"][0][1] -= 1
    result = check(receipt)
    assert {row["error"] for row in result["failures"]} == {
        "prefill pool allocation differed from its logged bytes and slots"}


def test_rejects_page_rounded_overage_and_decode_shrink(receipt):
    arm = receipt["arms"]["pp32-on-first"]
    arm["page_accounting"][0][3] = (1 << 28) + 1
    arm["decode_slots"][0] -= 1
    result = check(receipt)
    assert not result["passed"]
    assert {x["error"] for x in result["failures"]} == {
        "decode capacity changed", "prefill pool exceeded its page budget"}


@pytest.mark.parametrize("records", (1, 4))
def test_requires_one_decode_capacity_record_per_request_even_when_equal(receipt, records):
    for side in ("off-first", "on-first"):
        receipt["arms"][f"pp16-{side}"]["decode_slots"] = [256] * records
    with pytest.raises(ValueError, match="one positive decode capacity record per request"):
        check(receipt)


def test_disabled_arm_rejects_reuse_without_allocations(receipt):
    receipt["arms"]["pp8-off-first"]["reuse"] = [[2, 4096, 4096, 4096]]
    with pytest.raises(ValueError, match="disabled arm reported speculative prefill allocation or reuse"):
        check(receipt)


def test_context_must_match_even_when_otherwise_fast(receipt):
    receipt["arms"]["pp8-on-first"]["context"] = 1024
    with pytest.raises(ValueError, match="context"):
        check(receipt)


def test_natural_gate_rejects_forced_generation(receipt):
    arm = receipt["arms"]["pp16-on-first"]
    arm["fixed_targets"] = [r["tokens"] for r in arm["requests"]]
    with pytest.raises(ValueError, match="natural generation"):
        check(receipt)


def test_device_schedule_keeps_natural_order_and_fixed_controls():
    for rows in (8, 16, 32):
        scenario = [(tag, on) for count, tag, on in cases() if count == rows]
        expected = [("off-first", False), ("on-first", True), ("on-reverse", True), ("off-reverse", False)]
        assert scenario == expected + ([("fixed-off", False), ("fixed-on", True)] if rows != 8 else [])


def test_device_collector_requires_both_io_phases():
    prefill = b'{"ev":"ssd.place.layer","decode":false,"read_bytes":19}'
    batch = b'{"ev":"ssd.prefill.layer","layer":0,"n_tokens":16}'
    decode = b'{"ev":"ssd.place.layer","decode":true,"read_bytes":5}'
    assert phases([prefill, batch, decode, decode]) == ({"prefill": {"read_bytes": 19}, "decode": {"read_bytes": 10}}, 16)
    with pytest.raises(RuntimeError, match="I/O telemetry"):
        phases([prefill, batch])
    with pytest.raises(RuntimeError, match="grouped prefill telemetry"):
        phases([prefill, decode])


def test_device_collector_drives_native_and_fixed_token_requests(monkeypatch):
    prompt, target = [4, 5], list(range(16))
    events = [{"tokens": [token]} for token in target]
    events.append({"stop": True, "timings": {"prompt_n": 2, "predicted_n": 16, "cache_n": 0}})
    wire = "".join("data: " + json.dumps(event) + "\n\n" for event in events).encode()
    posted = []

    def urlopen(request, timeout):
        posted.append(json.loads(request.data))
        return io.BytesIO(wire)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    assert completion("http://127.0.0.1:1", prompt, None, 1)["tokens"] == target
    assert completion("http://127.0.0.1:1", prompt, target, 1)["tokens"] == target
    assert "grammar" not in posted[0] and posted[1]["grammar"].startswith("root ::= <[0]> <[1]>")
    assert not posted[0]["cache_prompt"] and posted[0]["prompt"] == prompt


def test_actual_prefill_boundary_catches_growth_reported_as_decode():
    release = "[ssd_vram_prefill_scratch] status=released bytes=512 phase=decode\n"
    alloc = "[ssd_vram_tier] reason=allocated budget_bytes=2048 capacity_bytes=2048 slots=4\n"
    log = release + "slot update_slots: new prompt, n_ctx_slot = 262144\n"
    assert early_allocations(log + "[ssd_vram_elastic] event=decode_grow\n" + alloc + release) == [[2048, 4]]
    assert early_allocations(log + release + alloc) == []
    with pytest.raises(RuntimeError, match="boundary"):
        early_allocations(log + alloc)


def test_early_incremental_allocations_measure_peak_before_decode():
    release = "[ssd_vram_prefill_scratch] status=released bytes=512 phase=decode\n"
    grow = "[ssd_prefill_seed_grow] slots=2 bytes=1024 charged=4096\n"
    bigger = "[ssd_prefill_seed_grow] slots=4 bytes=2048 charged=8192\n"
    trial = "[ssd_prefill_seed_trial] rows=28 slots=4 bytes=2048 charged=8192 limit=8192 amortized=1\n"
    log = bigger + "slot update_slots: new prompt, n_ctx_slot = 262144\n"
    assert early_allocations(log + grow + bigger + trial + release + bigger) == [[2048, 4]]
    with pytest.raises(RuntimeError, match="cumulative prefill pool growth"):
        early_allocations(log + bigger + grow + trial + release)
    with pytest.raises(RuntimeError, match="accounting summary before decode"):
        early_allocations(log + grow + bigger + release + trial)
    with pytest.raises(RuntimeError, match="page charge 4096 differs from observed 8192"):
        early_allocations(log + grow + bigger + trial.replace("charged=8192", "charged=4096") + release)
