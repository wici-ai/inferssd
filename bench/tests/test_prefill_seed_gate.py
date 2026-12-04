import io
import json
from pathlib import Path
import sys
import urllib.request

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "device"))
from prefill_seed_gate import evaluate
from prefill_seed_regression import cases, completion, early_allocations, phases


@pytest.fixture
def receipt():
    arms = {}
    for rows in (8, 16, 32):
        sides = ["off-first", "on-first"]
        if rows != 8:
            sides += ["off-reverse", "on-reverse", "fixed-off", "fixed-on"]
        for side in sides:
            enabled = "on" in side
            active = enabled and rows == 32
            slots, logical, charged, cap, amortized = (64, 1 << 25, 1 << 26, 1 << 28, 1) if active else (0, 0, 0, 0, 0)
            targets = [list(range(16)) for _ in range(3)]
            arms[f"pp{rows}-{side}"] = {
                "context": 262144, "prompt": list(range(rows)), "decode_slots": [256] * 3,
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


def test_natural_third_request_regression_is_not_hidden_by_second_request(receipt):
    for side in ("on-first", "on-reverse"):
        rows = receipt["arms"][f"pp16-{side}"]["requests"]
        rows[1].update(ttft=0.5, postfirst=0.2, wall=0.7)
        rows[2].update(postfirst=2.3, wall=3.3)
    result = check(receipt)
    assert not result["passed"]
    assert any(x["scenario"] == "16 natural" and x["request"] == 3 and x["metric"] == "postfirst"
               for x in result["failures"])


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


def test_rejects_page_rounded_overage_and_decode_shrink(receipt):
    arm = receipt["arms"]["pp32-on-first"]
    arm["page_accounting"][0][3] = (1 << 28) + 1
    arm["decode_slots"][0] -= 1
    result = check(receipt)
    assert not result["passed"]
    assert {x["error"] for x in result["failures"]} == {
        "decode capacity changed", "prefill pool exceeded its page budget"}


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
    for rows in (16, 32):
        scenario = [(tag, on) for count, tag, on in cases() if count == rows]
        assert scenario == [("off-first", False), ("on-first", True), ("on-reverse", True), ("off-reverse", False),
                            ("fixed-off", False), ("fixed-on", True)]


def test_device_collector_requires_both_io_phases():
    prefill = b'{"ev":"ssd.place.layer","decode":false,"read_bytes":19}'
    decode = b'{"ev":"ssd.place.layer","decode":true,"read_bytes":5}'
    assert phases([prefill, decode, decode]) == {"prefill": {"read_bytes": 19}, "decode": {"read_bytes": 10}}
    with pytest.raises(RuntimeError, match="telemetry"):
        phases([prefill])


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
