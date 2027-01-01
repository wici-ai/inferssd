"""Run an interactive client in the caller's terminal with its own process tree."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from inferssd.platform.process import Process, stop_owned
from inferssd.platform.windows import win32
from inferssd.platform.windows.process import create


def _watch(child: Process, verify: Callable[[], None]) -> int:
    while True:
        try:
            # The client owns its HTTP connections. Recheck listener ownership once a second
            # even while the terminal is idle, without polling the model generation endpoint.
            status = child.wait(timeout=1)
        except subprocess.TimeoutExpired:
            verify()
            continue
        if sys.platform == "win32":
            # STATUS_CONTROL_C_EXIT can arrive before Python receives its console interrupt.
            return 130 if status == 0xC000013A else status
        return 128 - status if status < 0 else status


def _windows(argv: list[str], env: dict[str, str], verify: Callable[[], None]) -> int:
    # Share the foreground console, but assign the suspended client to a private job before it
    # can launch helpers. Never broadcast a console interrupt to the shell or other clients.
    job = win32.create_job(kill_on_close=True, memory_limit=None)
    try:
        child = create(argv, env=env, job=job)
        try:
            return _watch(child, verify)
        finally:
            if win32.job_active(job):
                win32.terminate_job(job, 1)
            child.wait(timeout=5)
            # Job termination is asynchronous. Wait for descendants to release config files.
            deadline = time.monotonic() + 5
            while win32.job_active(job):
                if time.monotonic() >= deadline:
                    raise RuntimeError("The coding client's process tree did not exit")
                time.sleep(0.05)
    finally:
        win32.close(job)


@contextmanager
def _terminal() -> Iterator[bool]:
    """Preserve terminal ownership and modes, including if the client dies in raw mode."""
    if sys.platform == "win32" or not os.isatty(0):
        yield False
        return
    import termios

    previous = os.tcgetpgrp(0)
    if previous != os.getpgrp():
        raise RuntimeError("Start the coding client from a foreground terminal")
    settings = termios.tcgetattr(0)
    try:
        yield True
    finally:
        # tcsetpgrp from a background group would otherwise suspend the supervisor.
        saved = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTTOU})
        try:
            os.tcsetpgrp(0, previous)
            termios.tcsetattr(0, termios.TCSANOW, settings)
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, saved)


def _posix(argv: list[str], env: dict[str, str], verify: Callable[[], None]) -> int:
    if sys.platform == "win32":
        raise RuntimeError("Process groups require POSIX")
    # Unlike start_new_session, setpgrp keeps the controlling terminal. Python 3.11 added
    # process_group to Popen, replacing the older preexec_fn spelling of setpgrp.
    options: dict[str, Any] = (
        {"process_group": 0} if sys.version_info >= (3, 11) else {"preexec_fn": os.setpgrp}
    )
    with _terminal() as interactive:
        child = subprocess.Popen(argv, env=env, **options)
        try:
            if interactive:
                try:
                    os.tcsetpgrp(0, child.pid)
                    # Reading before the handoff may have stopped the child on SIGTTIN.
                    os.killpg(child.pid, signal.SIGCONT)
                except ProcessLookupError:
                    pass  # the client already exited
            return _watch(child, verify)
        finally:
            if not stop_owned(child, timeout=1)["group_gone"]:
                raise RuntimeError("The coding client's process group did not exit")


def supervise(argv: list[str], env: dict[str, str], verify: Callable[[], None]) -> int:
    if sys.platform == "win32":
        return _windows(argv, env, verify)
    return _posix(argv, env, verify)
