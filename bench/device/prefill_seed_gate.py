#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Gate bounded prefill seeding using natural ABBA and fixed-token device runs."""

import argparse
import json
import math
from pathlib import Path
import re
from statistics import median


LIMITS = {
    # A regression must exceed both the relative and absolute noise allowance.
    "ttft": (0.10, 0.10),
    "wall": (0.10, 0.15),
    "postfirst": (0.12, 0.15),
    "prefill_bytes": (0.08, 8 << 20),
    "decode_bytes": (0.20, 32 << 20),
}
REUSE_TTFT_LIMIT = (0.05, 0.05)


def early_allocations(log):
    _, present, prompt_log = log.partition("new prompt,")
    prefill_end = re.search(r"\[ssd_vram_prefill_scratch\] status=released [^\r\n]+ phase=decode", prompt_log)
    if not present or prefill_end is None:
        raise RuntimeError("server log lacks the first prefill-to-decode boundary")
    prefill = prompt_log[:prefill_end.start()]
    allocations = [list(map(int, row)) for row in re.findall(
        r"reason=allocated .*?capacity_bytes=(\d+) slots=(\d+)", prefill)]
    peak_slots = peak_bytes = peak_charge = 0
    for slots, logical, charged in re.findall(
            r"\[ssd_prefill_seed_grow\] slots=(\d+) bytes=(\d+) charged=(\d+)", prefill):
        slots, logical, charged = map(int, (slots, logical, charged))
        if not (slots > peak_slots and logical > peak_bytes and charged > peak_charge and logical <= charged):
            raise RuntimeError("invalid cumulative prefill pool growth")
        peak_slots, peak_bytes, peak_charge = slots, logical, charged
    if peak_slots:
        charges = re.findall(r"\[ssd_prefill_seed_trial\] rows=\d+ slots=\d+ bytes=\d+ charged=(\d+)\b", prefill)
        if len(charges) != 1:
            raise RuntimeError("incremental prefill pool lacks one accounting summary before decode")
        if int(charges[0]) != peak_charge:
            raise RuntimeError(f"prefill pool reported page charge {charges[0]} differs from observed {peak_charge}")
        allocations.append([peak_bytes, peak_slots])
    return allocations


def metrics(request):
    phases = request["phases"]
    return {key: request[key] for key in ("ttft", "wall", "postfirst")} | {
        name + "_bytes": phases[name]["read_bytes"] for name in ("prefill", "decode")
    }


def slower_than(base, candidate, limits):
    relative, absolute = limits
    return candidate > base + max(base * relative, absolute)


def compare(pairs, scenario, failures, *, check_reuse_ttft=False):
    output = []
    for index in range(3):
        before = [metrics(a["requests"][index]) for a, _ in pairs]
        after = [metrics(b["requests"][index]) for _, b in pairs]
        histories = [([r["tokens"] for r in a["requests"][:index + 1]],
                      [r["tokens"] for r in b["requests"][:index + 1]]) for a, b in pairs]
        # Tighter TTFT tolerance for the request that first reuses seeded
        # weights. Both orders must reproduce their prior and current output.
        matched_reuse = check_reuse_ttft and index == 1 and len(pairs) == 2 and all(a == b for a, b in histories)
        for name, limits in LIMITS.items():
            recurring_reuse_slowdown = matched_reuse and name == "ttft" and all(
                slower_than(a[name], b[name], REUSE_TTFT_LIMIT) for a, b in zip(before, after))
            if recurring_reuse_slowdown:
                limits = REUSE_TTFT_LIMIT
            relative, absolute = limits
            base = median([row[name] for row in before])
            candidate = median([row[name] for row in after])
            slower = [i for i, (a, b) in enumerate(zip(before, after)) if slower_than(a[name], b[name], limits)]
            row = {"scenario": scenario, "request": index + 1, "metric": name,
                   "base": base, "candidate": candidate, "limit": base + max(base * relative, absolute),
                   "paired": [[a[name], b[name]] for a, b in zip(before, after)]}
            if recurring_reuse_slowdown:
                row["matched_reuse_ttft"] = True
            output.append(row)
            if not slower:
                continue
            # The second request can warm the exact experts the third one
            # needs. A single-order change can be attributed to a different
            # trajectory only if the opposite baseline reproduced the whole
            # token history and the same cost. Recurring slowdowns always fail.
            corroborated = []
            if len(slower) < len(pairs):
                for order in slower:
                    for control, (history, _) in enumerate(histories):
                        if (control != order and history == histories[order][1]
                                and not slower_than(before[control][name], after[order][name], limits)):
                            corroborated.append({"order": order, "baseline_order": control})
                            break
            if len(corroborated) != len(slower):
                failures.append(row)
            else:
                row["baseline_reproduced_trajectory"] = corroborated
    return output


def evaluate(receipt, context, budget):
    arms = receipt["arms"]
    failures = []
    measurements = []

    def pair(rows, off, on, active):
        before, after = (arms[f"pp{rows}-{name}"] for name in (off, on))
        if before["prompt"] != after["prompt"] or len(before["prompt"]) != rows:
            raise ValueError(f"unequal or incorrect prompt for {rows} rows")
        for arm in (before, after):
            if not off.startswith("fixed-") and arm["fixed_targets"] is not None:
                raise ValueError(f"natural generation used a fixed output for {rows} rows")
            if arm["context"] != context or len(arm["requests"]) != 3:
                raise ValueError(f"unexpected context or request count for {rows} rows")
            first_group_rows = arm["first_group_rows"]
            if type(first_group_rows) is not int or not 1 < first_group_rows <= rows:
                raise ValueError(f"invalid first prefill group for {rows} rows")
            decode_slots = arm["decode_slots"]
            if len(decode_slots) != len(arm["requests"]) or not all(type(n) is int and n > 0 for n in decode_slots):
                raise ValueError(f"expected one positive decode capacity record per request for {rows} rows")
            for request in arm["requests"]:
                if len(request["tokens"]) != 16:
                    raise ValueError(f"incomplete decode for {rows} rows")
                data = metrics(request)
                if any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in data.values()):
                    raise ValueError(f"invalid metrics for {rows} rows")
                if not 0 < data["ttft"] < data["wall"] or not 0 < data["postfirst"] < data["wall"]:
                    raise ValueError(f"invalid request boundaries for {rows} rows")
        if before["decode_slots"] != after["decode_slots"]:
            failures.append({"scenario": f"{rows} {on}", "error": "decode capacity changed"})
        if before["page_accounting"] or before["early_allocations"] or before["reuse"]:
            raise ValueError(f"the disabled arm reported speculative prefill allocation or reuse for {rows} rows")
        if active:
            if len(after["page_accounting"]) != 1:
                raise ValueError(f"missing page accounting for an eligible {rows}-row prompt")
            logged_rows, slots, logical, charged, cap, amortized = after["page_accounting"][0]
            if logged_rows != after["first_group_rows"]:
                failures.append({"scenario": f"{rows} {on}", "error": "prefill pool rows differed from the first measured group"})
            if not 0 < logical <= charged <= cap <= budget:
                failures.append({"scenario": f"{rows} {on}", "error": "prefill pool exceeded its page budget"})
            if slots <= 0 or after["early_allocations"] != [[logical, slots]]:
                failures.append({"scenario": f"{rows} {on}", "error": "prefill pool allocation differed from its logged bytes and slots"})
            if not amortized or not any(x[2] > 0 for x in after["reuse"]):
                failures.append({"scenario": f"{rows} {on}", "error": "eligible pool did not retain and reuse weights"})
        elif after["page_accounting"] or after["early_allocations"] or after["reuse"]:
            failures.append({"scenario": f"{rows} {on}", "error": "ineligible prompt opened a pool"})
        return before, after

    for rows, active in ((8, False), (16, False), (32, True)):
        natural = [pair(rows, "off-" + order, "on-" + order, active) for order in ("first", "reverse")]
        if natural[0][0]["prompt"] != natural[1][0]["prompt"]:
            raise ValueError(f"natural orders used different {rows}-row prompts")
        # Compare each request position across both orders. Improvements in an
        # earlier request cannot conceal a regression in a later request.
        measurements += compare(natural, f"{rows} natural", failures, check_reuse_ttft=active)
        if rows == 8:
            continue
        fixed = pair(rows, "fixed-off", "fixed-on", active)
        if any(arm["prompt"] != natural[0][0]["prompt"] for arm in fixed):
            raise ValueError(f"fixed-output comparison changed its {rows}-row prompt")
        targets = [row["tokens"] for row in natural[0][0]["requests"]]
        if any(arm["fixed_targets"] != targets or [row["tokens"] for row in arm["requests"]] != targets for arm in fixed):
            failures.append({"scenario": f"{rows} fixed", "error": "decode tokens differed from the recorded baseline"})
        measurements += compare([fixed], f"{rows} fixed", failures)

    return {"passed": not failures, "context": context, "seed_budget": budget,
            "measurements": measurements, "failures": failures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--context", required=True, type=int)
    parser.add_argument("--seed-budget", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.context <= 0 or args.seed_budget <= 0:
        parser.error("context and seed budget must be positive")
    try:
        result = evaluate(json.loads(args.receipt.read_bytes()), args.context, args.seed_budget)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(2, f"{error}\n")
    print(json.dumps({"passed": result["passed"], "failures": result["failures"]}))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
