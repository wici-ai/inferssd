"""Which of a run's memory samples are written: all of the load, then few unless memory moves."""

import argparse
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_engine_runtime import policy

from inferssd.platform import worker
from inferssd.platform.worker import (
    SAMPLES_DENSE_SECONDS,
    SAMPLES_SPARSE_SECONDS,
    keep_sample,
)

GIB = 1024**3


def sample(at: float, rss: float = 20 * GIB, available: float = 40 * GIB) -> dict:
    return {"monotonic": at, "rss_bytes": rss, "available_bytes": available}


def kept(samples: list, started: float = 0.0) -> list:
    """The samples of a run that are written, each judged against the last one written."""
    written = None
    result = []
    for value in samples:
        if keep_sample(value, started, written):
            written = value
            result.append(value)
    return result


def test_every_sample_of_the_load_is_kept():
    load = [sample(0.5 * n) for n in range(int(SAMPLES_DENSE_SECONDS * 2) + 1)]
    assert kept(load) == load


def test_a_steady_run_keeps_one_sample_every_thirty_seconds():
    hour = [sample(SAMPLES_DENSE_SECONDS + 0.5 * n) for n in range(1, 2 * 3600 + 1)]
    written = kept([sample(SAMPLES_DENSE_SECONDS)] + hour)[1:]
    assert len(written) == 3600 / SAMPLES_SPARSE_SECONDS
    gaps = {b["monotonic"] - a["monotonic"] for a, b in zip(written, written[1:])}
    assert gaps == {SAMPLES_SPARSE_SECONDS}


def test_memory_that_moves_is_written_as_it_moves():
    # the host's available memory falls by 1 GiB a second from 40 GiB: each second is over 2%
    start = SAMPLES_DENSE_SECONDS + 100
    falling = [sample(start + n, available=(40 - n) * GIB) for n in range(1, 11)]
    assert kept([sample(start)] + falling)[1:] == falling
    # the server's own memory growing counts the same
    growing = [sample(start + n, rss=(20 + n) * GIB) for n in range(1, 4)]
    assert kept([sample(start)] + growing)[1:] == growing
    # under 2% is not a move
    still = [sample(start + n, rss=20.1 * GIB, available=39.9 * GIB) for n in range(1, 11)]
    assert kept([sample(start)] + still) == [sample(start)]


def test_a_sample_without_the_figures_follows_the_clock_alone():
    start = SAMPLES_DENSE_SECONDS + 100
    first = {"monotonic": start}
    assert not keep_sample({"monotonic": start + 1}, 0.0, first)
    assert keep_sample({"monotonic": start + SAMPLES_SPARSE_SECONDS}, 0.0, first)


def test_worker_keeps_memory_samples_stream_open_across_samples(tmp_path, monkeypatch):
    out = tmp_path / "run"
    out.mkdir()
    p = policy(tmp_path)
    sample_path = out / "memory-samples.jsonl"
    stream = None
    real_open = Path.open

    def guarded_open(self, *a, **kw):
        nonlocal stream
        mode = a[0] if a else kw.get("mode", "r")
        if self == sample_path and "a" in str(mode):
            if stream is not None:
                raise PermissionError(13, "Permission denied", str(self))
            stream = real_open(self, *a, **kw)
            return stream
        return real_open(self, *a, **kw)

    class Lease:
        fd = 88

        def __init__(self, *a, **kw):
            pass

        def check(self):
            pass

        def close(self):
            pass

    ticks = iter([10.0, 10.0, 10.5, 10.5, 11.0, 11.0, 11.5])
    samples_taken = 0

    class Resources:
        scope, baseline = None, None

        def __init__(self, _):
            pass

        def prepare(self):
            self.baseline = {}
            return {}

        def sample(self, pid):
            nonlocal samples_taken
            if pid is None:
                return {"after": True}
            samples_taken += 1
            if samples_taken >= 3:
                (out / "STOP").touch()
            return {"available_bytes": 1000 * samples_taken}

    child = SimpleNamespace(pid=123, returncode=None)
    child.poll = lambda: child.returncode

    def stop(c, _seconds):
        c.returncode = 0
        return {"group_gone": True}

    def check_visible(_seconds):
        lines = sample_path.read_text(encoding="utf-8").splitlines()
        assert len(lines) == samples_taken
        assert json.loads(lines[-1])["available_bytes"] == 1000 * samples_taken

    monkeypatch.setattr(Path, "open", guarded_open)
    monkeypatch.setattr(worker, "Lease", Lease)
    monkeypatch.setattr(worker, "Resources", Resources)
    monkeypatch.setattr(worker, "spawn_owned", lambda *a, **kw: child)
    monkeypatch.setattr(worker, "stop_owned", stop)
    monkeypatch.setattr(worker.signal, "signal", lambda *a: None)
    monkeypatch.setattr(
        worker, "time", SimpleNamespace(sleep=check_visible, monotonic=ticks.__next__)
    )
    monkeypatch.setenv("INFERSSD_INTERNAL_SERVER_ENV", "{}")

    args = argparse.Namespace(socket="unused", lock_dev=1, lock_ino=2)
    result = worker.run_worker(args, {"directory": str(out), "argv": ["/fixture/server"]}, p)
    assert result == 0, (out / "ownership.json").read_text(encoding="utf-8")
    assert stream is not None and stream.closed
    assert json.loads((out / "resources-after.json").read_text(encoding="utf-8")) == {"after": True}
    rows = [json.loads(line) for line in sample_path.read_text(encoding="utf-8").splitlines()]
    assert [row["available_bytes"] for row in rows] == [1000, 2000, 3000]


def test_worker_tolerates_transient_resource_sample_timeout(tmp_path, monkeypatch):
    out = tmp_path / "run"
    out.mkdir()
    p = policy(tmp_path)
    sample_path = out / "memory-samples.jsonl"

    class Lease:
        fd = 88

        def __init__(self, *a, **kw):
            pass

        def check(self):
            pass

        def close(self):
            pass

    ticks = iter([10.0, 10.0, 10.5, 10.5, 20.5, 21.0])
    calls = 0

    class Resources:
        scope, baseline = None, None

        def __init__(self, _):
            pass

        def prepare(self):
            self.baseline = {}
            return {}

        def sample(self, pid):
            nonlocal calls
            if pid is None:
                return {"after": True}
            calls += 1
            if calls == 2:
                raise subprocess.TimeoutExpired(["sysctl", "-n", "vm.swapusage"], 10)
            if calls >= 3:
                (out / "STOP").touch()
            return {"available_bytes": 1000 * calls}

    child = SimpleNamespace(pid=123, returncode=None)
    child.poll = lambda: child.returncode

    def stop(c, _seconds):
        c.returncode = 0
        return {"group_gone": True}

    monkeypatch.setattr(worker, "Lease", Lease)
    monkeypatch.setattr(worker, "Resources", Resources)
    monkeypatch.setattr(worker, "spawn_owned", lambda *a, **kw: child)
    monkeypatch.setattr(worker, "stop_owned", stop)
    monkeypatch.setattr(worker.signal, "signal", lambda *a: None)
    monkeypatch.setattr(
        worker, "time", SimpleNamespace(sleep=lambda _s: None, monotonic=ticks.__next__)
    )
    monkeypatch.setenv("INFERSSD_INTERNAL_SERVER_ENV", "{}")

    args = argparse.Namespace(socket="unused", lock_dev=1, lock_ino=2)
    result = worker.run_worker(args, {"directory": str(out), "argv": ["/fixture/server"]}, p)
    receipt = json.loads((out / "ownership.json").read_text(encoding="utf-8"))
    assert result == 0, receipt
    assert receipt["status"] == "passed"
    assert receipt["stop_reason"] == "run_stop"
    rows = [json.loads(line) for line in sample_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 3
    assert rows[0]["available_bytes"] == 1000
    assert rows[1]["sample_timeout"] is True
    assert rows[1]["consecutive_timeouts"] == 1
    assert rows[1]["timeout_seconds"] == 10
    assert rows[1]["command"] == ["sysctl", "-n", "vm.swapusage"]
    assert rows[2]["available_bytes"] == 3000


@pytest.mark.parametrize(
    ("sample_seconds", "expected_counts"), [(10, [1, 2, 3]), (20, [1, 2]), (30, [1])]
)
def test_worker_fails_on_sustained_resource_sample_timeouts(
    tmp_path, monkeypatch, sample_seconds, expected_counts
):
    out = tmp_path / "run"
    out.mkdir()
    p = policy(tmp_path)
    sample_path = out / "memory-samples.jsonl"

    class Lease:
        fd = 88

        def __init__(self, *a, **kw):
            pass

        def check(self):
            pass

        def close(self):
            pass

    now = 0.0

    class Resources:
        scope, baseline = None, None

        def __init__(self, _):
            pass

        def prepare(self):
            self.baseline = {}
            return {}

        def sample(self, pid):
            nonlocal now
            if pid is None:
                return {"after": True}
            # Darwin can wait on multiple probes before raising the first timeout.
            now += sample_seconds
            if now > sample_seconds * len(expected_counts):
                (out / "STOP").touch()
            raise subprocess.TimeoutExpired(["sysctl", "-n", "vm.swapusage"], 10)

    child = SimpleNamespace(pid=123, returncode=None)
    child.poll = lambda: child.returncode

    def stop(c, _seconds):
        c.returncode = -9
        return {"group_gone": True}

    monkeypatch.setattr(worker, "Lease", Lease)
    monkeypatch.setattr(worker, "Resources", Resources)
    monkeypatch.setattr(worker, "spawn_owned", lambda *a, **kw: child)
    monkeypatch.setattr(worker, "stop_owned", stop)
    monkeypatch.setattr(worker.signal, "signal", lambda *a: None)
    monkeypatch.setattr(
        worker, "time", SimpleNamespace(sleep=lambda _s: None, monotonic=lambda: now)
    )
    monkeypatch.setenv("INFERSSD_INTERNAL_SERVER_ENV", "{}")

    args = argparse.Namespace(socket="unused", lock_dev=1, lock_ino=2)
    result = worker.run_worker(args, {"directory": str(out), "argv": ["/fixture/server"]}, p)
    receipt = json.loads((out / "ownership.json").read_text(encoding="utf-8"))
    assert result == 1
    assert receipt["status"] == "failed"
    assert receipt["stop_reason"] == "exception:TimeoutExpired"
    rows = [json.loads(line) for line in sample_path.read_text(encoding="utf-8").splitlines()]
    assert [row["consecutive_timeouts"] for row in rows] == expected_counts


def test_worker_preserves_run_stop_when_stop_arrives_during_sample_timeout(tmp_path, monkeypatch):
    out = tmp_path / "run"
    out.mkdir()
    p = policy(tmp_path)

    class Lease:
        fd = 88

        def __init__(self, *a, **kw):
            pass

        def check(self):
            pass

        def close(self):
            pass

    ticks = iter([10.0, 20.0, 30.0])

    class Resources:
        scope, baseline = None, None

        def __init__(self, _):
            pass

        def prepare(self):
            self.baseline = {}
            return {}

        def sample(self, pid):
            if pid is None:
                return {"after": True}
            (out / "STOP").touch()
            raise subprocess.TimeoutExpired(["sysctl", "-n", "vm.swapusage"], 10)

    child = SimpleNamespace(pid=123, returncode=None)
    child.poll = lambda: child.returncode

    def stop(c, _seconds):
        c.returncode = 0
        return {"group_gone": True}

    monkeypatch.setattr(worker, "Lease", Lease)
    monkeypatch.setattr(worker, "Resources", Resources)
    monkeypatch.setattr(worker, "spawn_owned", lambda *a, **kw: child)
    monkeypatch.setattr(worker, "stop_owned", stop)
    monkeypatch.setattr(worker.signal, "signal", lambda *a: None)
    monkeypatch.setattr(
        worker, "time", SimpleNamespace(sleep=lambda _s: None, monotonic=ticks.__next__)
    )
    monkeypatch.setenv("INFERSSD_INTERNAL_SERVER_ENV", "{}")

    args = argparse.Namespace(socket="unused", lock_dev=1, lock_ino=2)
    result = worker.run_worker(args, {"directory": str(out), "argv": ["/fixture/server"]}, p)
    receipt = json.loads((out / "ownership.json").read_text(encoding="utf-8"))
    assert result == 0, receipt
    assert receipt["status"] == "passed"
    assert receipt["stop_reason"] == "run_stop"
