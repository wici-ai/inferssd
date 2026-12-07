# SPDX-License-Identifier: Apache-2.0
"""Partition the exact CTest CI inventory into deterministic, balanced jobs."""

import json
from pathlib import Path
import sys


def estimate(name: str) -> int:
    if name.startswith("ssd_cpu_sink_swiglu_workspace_iq3_"):
        return 115
    if name.startswith("ssd_cpu_sink_swiglu_workspace_iq1_"):
        return 55
    if name.startswith("ssd_cpu_sink_swiglu_workspace_"):
        return 22
    if name.startswith("ssd_cpu_sink_swiglu_q2"):
        return 72
    if name.startswith("ssd_cpu_sink_swiglu"):
        return 55
    if name.startswith("ssd_cpu_sink_activation_"):
        return 10
    return {
        "test-kv-cache-grow-deepseek41": 100,
        "test-dsv41-engram-layouts": 55,
        "qwen4_dspark": 30,
        "qwen4_tokenizer": 30,
        "gallocr_moe_fusion": 25,
        "sched_uma_zero_copy": 38,
        "ssd_spilled_kv_cpu_attn": 32,
        "test-cpu-softplus": 25,
        "test-llama-archs-nextn": 22,
    }.get(name, 2)


def main() -> None:
    shard, count = map(int, sys.argv[1:3])
    destination = Path(sys.argv[3])
    if not 1 <= shard <= count:
        raise SystemExit(f"Invalid CTest shard {shard}/{count}")
    tests = json.load(sys.stdin)["tests"]
    if len({test["name"] for test in tests}) != len(tests):
        raise SystemExit("CTest CI inventory contains duplicate names")
    groups = [[] for _ in range(count)]
    duration = [0] * count
    ordered = sorted(tests, key=lambda test: (-estimate(test["name"]), test["name"]))
    # Give the longest fixtures a runner to themselves on wider matrices.
    # Adding even a small test to them extends the workflow's critical path.
    isolated = [test for test in ordered if estimate(test["name"]) >= 100][:count // 4]
    for index, test in enumerate(isolated):
        groups[index].append(test)
    for test in ordered[len(isolated):]:
        index = min(range(len(isolated), count), key=duration.__getitem__)
        groups[index].append(test)
        duration[index] += estimate(test["name"])
    selected = groups[shard - 1]
    if not selected:
        raise SystemExit(f"CTest shard {shard}/{count} has no tests")
    portable = []
    device = []
    for test in selected:
        labels = next((prop["value"] for prop in test["properties"] if prop["name"] == "LABELS"), [])
        (device if "device" in labels else portable).append(test["name"])
    for filename, names in (("portable", portable), ("device", device)):
        # CTest treats --tests-from-file as exact names, with one name per line.
        (destination / filename).write_bytes("".join(f"{name}\n" for name in names).encode())
    print(f"CTest shard {shard}/{count}: {len(portable)} portable and {len(device)} device tests of {len(tests)}")


if __name__ == "__main__":
    main()
