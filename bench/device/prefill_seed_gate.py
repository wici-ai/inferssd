#!/usr/bin/env python3
"""Gate bounded prefill seeding using natural ABBA and fixed-token device runs."""

import argparse
import json
import math
from pathlib import Path
from statistics import median


LIMITS = {
    # A regression must exceed both the relative and absolute noise allowance.
    "ttft": (0.10, 0.10),
    "wall": (0.10, 0.15),
    "postfirst": (0.12, 0.15),
    "prefill_bytes": (0.08, 8 << 20),
    "decode_bytes": (0.20, 32 << 20),
}


def metrics(request):
    phases = request["phases"]
    return {key: request[key] for key in ("ttft", "wall", "postfirst")} | {
        name + "_bytes": phases[name]["read_bytes"] for name in ("prefill", "decode")
    }


def compare(pairs, scenario, failures):
    output = []
    for index in range(3):
        before = [metrics(a["requests"][index]) for a, _ in pairs]
        after = [metrics(b["requests"][index]) for _, b in pairs]
        histories = [([r["tokens"] for r in a["requests"][:index + 1]],
                      [r["tokens"] for r in b["requests"][:index + 1]]) for a, b in pairs]
        for name, (relative, absolute) in LIMITS.items():
            def within(base, candidate):
                return candidate <= base + max(base * relative, absolute)

            base = median([row[name] for row in before])
            candidate = median([row[name] for row in after])
            slower = [i for i, (a, b) in enumerate(zip(before, after)) if not within(a[name], b[name])]
            row = {"scenario": scenario, "request": index + 1, "metric": name,
                   "base": base, "candidate": candidate, "limit": base + max(base * relative, absolute),
                   "paired": [[a[name], b[name]] for a, b in zip(before, after)]}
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
                        if control != order and history == histories[order][1] and within(before[control][name], after[order][name]):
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
            if not arm["decode_slots"] or not all(n > 0 for n in arm["decode_slots"]):
                raise ValueError(f"missing decode capacity for {rows} rows")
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
        if before["page_accounting"] or before["early_allocations"]:
            raise ValueError(f"the disabled arm opened a speculative pool for {rows} rows")
        if active:
            if len(after["page_accounting"]) != 1:
                raise ValueError(f"missing page accounting for an eligible {rows}-row prompt")
            logged_rows, slots, logical, charged, cap, amortized = after["page_accounting"][0]
            if logged_rows != rows or not 0 < logical <= charged <= cap <= budget or after["early_allocations"] != [[logical, slots]]:
                failures.append({"scenario": f"{rows} {on}", "error": "prefill pool exceeded its page budget"})
            if not slots or not amortized or not any(x[2] > 0 for x in after["reuse"]):
                failures.append({"scenario": f"{rows} {on}", "error": "eligible pool did not retain and reuse weights"})
        elif after["page_accounting"] or after["early_allocations"] or after["reuse"]:
            failures.append({"scenario": f"{rows} {on}", "error": "ineligible prompt opened a pool"})
        return before, after

    pair(8, "off-first", "on-first", False)
    for rows, active in ((16, False), (32, True)):
        natural = [pair(rows, "off-" + order, "on-" + order, active) for order in ("first", "reverse")]
        if natural[0][0]["prompt"] != natural[1][0]["prompt"]:
            raise ValueError(f"natural orders used different {rows}-row prompts")
        # Compare each request position across both orders. Improvements in an
        # earlier request cannot conceal a regression in a later request.
        measurements += compare(natural, f"{rows} natural", failures)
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
