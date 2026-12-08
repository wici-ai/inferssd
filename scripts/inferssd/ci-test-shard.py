# SPDX-License-Identifier: Apache-2.0
"""Partition the exact CTest CI inventory into deterministic, balanced jobs."""

import json
from pathlib import Path
import re
import sys

_CTEST_REGEX_META = re.compile(r"([.^$*+?{}\[\]\\|()])")
_MAX_PATTERN_CHARS = 8000


def _exact_patterns(names: list[str], max_chars: int = _MAX_PATTERN_CHARS) -> list[str]:
    """Build CTest 3.28+ compatible anchored exact-match regex chunks."""
    patterns: list[str] = []
    chunk: list[str] = []
    length = 4  # ^(...)$
    for name in names:
        escaped = _CTEST_REGEX_META.sub(r"\\\1", name)
        added = len(escaped) + (1 if chunk else 0)
        if chunk and length + added > max_chars:
            patterns.append(f"^({'|'.join(chunk)})$")
            chunk = [escaped]
            length = 4 + len(escaped)
        else:
            chunk.append(escaped)
            length += added
    if chunk:
        patterns.append(f"^({'|'.join(chunk)})$")
    return patterns


def estimate(name: str) -> int:
    if name.startswith("ssd_cpu_sink_swiglu_workspace_iq3_"):
        return 40
    if name.startswith("ssd_cpu_sink_swiglu_workspace_iq1_"):
        return 48
    if name.startswith("ssd_cpu_sink_swiglu_workspace_"):
        return 12
    if name.startswith("ssd_cpu_sink_swiglu_q2"):
        return 28
    if name.startswith("ssd_cpu_sink_swiglu"):
        return 20
    if name.startswith("ssd_cpu_sink_activation_"):
        return 5
    return {
        "test-kv-cache-grow-deepseek41": 100,
        "test-dsv41-engram-layouts": 55,
        "qwen4_dspark": 12,
        "qwen4_tokenizer": 22,
        "sched_cpu_overlap": 12,
        "gallocr_moe_fusion": 8,
        "sched_uma_zero_copy": 18,
        "ssd_spilled_kv_cpu_attn": 17,
        "ssd_kv_spill": 16,
        "ssd_kv_dynamic_q8": 17,
        "ssd_kv_tensor_limit": 18,
        "ssd_cpu_growable": 22,
        "fa_sparse_idx": 16,
        "kv_cache_iswa_state_at": 16,
        "kv_range_mask": 16,
        "test-cpu-softplus": 15,
        "test-gemma4-shared-kv": 14,
        "test-llama-archs-nextn": 24,
        "test-llama-archs-keep-at": 19,
        "test-server-adaptive-prefill": 17,
    }.get(name, 2)


def partition(tests: list[dict], shard: int, count: int) -> list[dict]:
    if not 1 <= shard <= count:
        raise SystemExit(f"Invalid CTest shard {shard}/{count}")
    if len({test["name"] for test in tests}) != len(tests):
        raise SystemExit("CTest CI inventory contains duplicate names")
    groups: list[list[dict]] = [[] for _ in range(count)]
    duration = [0] * count
    ordered = sorted(tests, key=lambda test: (-estimate(test["name"]), test["name"]))
    # Give the longest fixtures a runner to themselves on wider matrices.
    isolated = [test for test in ordered if estimate(test["name"]) >= 70][: max(1, count // 4)]
    if count < 12:
        isolated = []
    for index, test in enumerate(isolated):
        groups[index].append(test)
    for test in ordered[len(isolated):]:
        index = min(range(len(isolated), count), key=duration.__getitem__)
        groups[index].append(test)
        duration[index] += estimate(test["name"])
    selected = groups[shard - 1]
    if not selected:
        raise SystemExit(f"CTest shard {shard}/{count} has no tests")
    return selected


def main() -> None:
    shard, count = map(int, sys.argv[1:3])
    destination = Path(sys.argv[3])
    tests = json.load(sys.stdin)["tests"]
    selected = partition(tests, shard, count)
    portable = []
    device = []
    for test in selected:
        labels = next((prop["value"] for prop in test["properties"] if prop["name"] == "LABELS"), [])
        (device if "device" in labels else portable).append(test["name"])
    for filename, names in (("portable", portable), ("device", device)):
        # Exact names and CTest 3.28+ compatible anchored -R regex chunks.
        (destination / filename).write_bytes("".join(f"{name}\n" for name in names).encode())
        patterns = _exact_patterns(names)
        (destination / f"{filename}.regex").write_bytes(
            "".join(f"{pattern}\n" for pattern in patterns).encode()
        )
    print(f"CTest shard {shard}/{count}: {len(portable)} portable and {len(device)} device tests of {len(tests)}")


if __name__ == "__main__":
    main()
