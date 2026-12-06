# SPDX-License-Identifier: Apache-2.0
"""Partition the exact CTest CI inventory into deterministic, balanced jobs."""

import json
from pathlib import Path
import sys


def estimate(name: str) -> int:
    if name.startswith("ssd_cpu_sink_swiglu_workspace_iq3_"):
        return 95
    if name.startswith("ssd_cpu_sink_swiglu_workspace_iq1_"):
        return 75
    if name.startswith("ssd_cpu_sink_swiglu_workspace_"):
        return 30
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
    for test in sorted(tests, key=lambda test: (-estimate(test["name"]), test["name"])):
        index = min(range(count), key=duration.__getitem__)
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
