# SPDX-License-Identifier: Apache-2.0
"""Verify the MAGI-2 direct reader against file bytes without loading a model."""

import argparse
import os
import tempfile
from pathlib import Path

from _magi2_ssd import Reader


def check_runs(file, fd, source, base, size):
    ids = [*range(33), 38, 39, 6, 6, 7]
    expected = b"".join(source[base + i * size : base + (i + 1) * size] for i in ids)
    for run, expected_ops in [(1, 38), (4, 12), (32, 5)]:
        for reuse in (False, True):
            reader = Reader(reuse_staging=reuse, read_run=run)
            assert reader.rows(fd, base, size, ids) == expected
            stats = reader.stats
            assert stats["ssd_read_requests"] == expected_ops
            assert stats["ssd_payload_bytes"] == len(expected)
            assert stats["ssd_requested_bytes"] >= len(expected)
            retained = stats["retained_staging_bytes"]
            assert bool(retained) == reuse
            print(f"run={run} reuse={reuse} ops={expected_ops} payload={len(expected)} "
                  f"requested={stats['ssd_requested_bytes']} retained={retained}")

            # The last aligned request ends past EOF, with its payload present.
            assert reader.rows(fd, base, size, [38, 39]) == source[base + 38 * size :]
            assert reader.stats["retained_staging_bytes"] == retained
            file.truncate(len(source) - 1)
            try:
                reader.rows(fd, base, size, [38, 39])
            except RuntimeError as error:
                assert "short expert read" in str(error)
            else:
                raise AssertionError("truncated run was accepted")
            os.pwrite(file.fileno(), source[-1:], len(source) - 1)
            assert reader.rows(fd, base, size, [38, 39]) == source[base + 38 * size :]
            reader.clear()
            assert reader.stats["retained_staging_bytes"] == reader.stats["ssd_read_requests"] == 0


def check_mixed_cache(fd, source, base, size):
    reader = Reader(reuse_packed=True, reuse_staging=True, read_run=4)
    reader.configure(1024, [size] * 3, 8 * 3 * size, 1)
    sources = [(fd, base + k * 10 * size, size) for k in range(3)]
    # The high partition (IDs >= 2 in this slice) admits rows. The next
    # batch mixes hits and misses; the two disk spans flank cached output.
    for ids, ops, hits in [([2, 3], 3, 0), ([0, 1, 2, 3, 4, 5], 6, 2)]:
        before = reader.stats
        packed = reader.experts(510, sources, ids)
        for data, (_, offset, _) in zip(packed, sources):
            assert data == b"".join(source[offset + i * size : offset + (i + 1) * size] for i in ids)
        after = reader.stats
        assert after["ssd_read_requests"] - before["ssd_read_requests"] == ops
        assert after["host_hits"] - before["host_hits"] == hits
        assert after["ssd_matrix_rows"] - before["ssd_matrix_rows"] == 3 * (len(ids) - hits)
    print("mixed cached and disk rows matched all three reference matrices")


def check_destinations(fd, source, base, size):
    reader = Reader(read_run=4)
    reader.configure(16, [size] * 3, 0, 1)
    sources = [(fd, base + k * 10 * size, size) for k in range(3)]
    ids = range(2, 6)
    n = len(ids) * size
    storage = [bytearray(n + 2) for _ in sources]
    views = [memoryview(buf)[1:-1] for buf in storage]
    for bad in (views[0][:-1], views[0][::2], bytes(n)):
        try:
            reader.experts_into(0, sources, ids, [*views[:2], bad])
        except (ValueError, BufferError):
            pass
        else:
            raise AssertionError("invalid expert destination was accepted")
    assert not reader.stats["ssd_payload_bytes"]
    reader.experts_into(0, sources, ids, views)
    for buf, (_, offset, _) in zip(storage, sources):
        assert buf == b"\0" + source[offset + 2 * size : offset + 6 * size] + b"\0"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host-cache", action="store_true", help="also verify hits in a finite memory cgroup")
    args = parser.parse_args()
    base, size = 123, 8190
    source = bytes(range(251)) * ((base + 40 * size) // 251 + 1)
    source = source[: base + 40 * size]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "expert-rows"
        path.write_bytes(source)
        with path.open("r+b", buffering=0) as file:
            fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
            try:
                check_runs(file, fd, source, base, size)
                check_destinations(fd, source, base, size)
                if args.host_cache:
                    check_mixed_cache(fd, source, base, size)
            finally:
                os.close(fd)


if __name__ == "__main__":
    main()
