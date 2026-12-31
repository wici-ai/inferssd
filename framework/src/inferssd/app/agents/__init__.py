"""Per-session local coding clients. Engine ownership stays with the caller."""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from inferssd.app.agents.discovery import Client, directories, resolve_client

__all__ = ["Client", "resolve_client"]


# Start from the host and terminal essentials. In particular, do not forward provider
# credentials, alternate routers, shell startup hooks, proxies, or telemetry destinations.
_INHERITED = frozenset(
    """
    HOME USER LOGNAME SHELL LANG LANGUAGE TERM TERM_PROGRAM TERM_PROGRAM_VERSION
    TERMINFO TERMINFO_DIRS COLORTERM NO_COLOR CLICOLOR TZ TMPDIR TMP TEMP
    XDG_RUNTIME_DIR USERPROFILE USERNAME HOMEDRIVE HOMEPATH SYSTEMROOT SYSTEMDRIVE
    WINDIR COMSPEC APPDATA LOCALAPPDATA PROGRAMDATA PROGRAMFILES PROGRAMFILES(X86)
    PROGRAMW6432 PATHEXT PROCESSOR_ARCHITECTURE NUMBER_OF_PROCESSORS WT_SESSION
    LC_ALL LC_CTYPE LC_MESSAGES LC_TIME LC_COLLATE LC_MONETARY LC_NUMERIC
    """.split()
)


def _environment() -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if key.upper() in _INHERITED}
    env["PATH"] = os.pathsep.join(map(str, directories()))
    if sys.platform == "win32":
        env["NoDefaultCurrentDirectoryInExePath"] = "1"
    return env


@contextmanager
def _client_home(name: str) -> Iterator[Path]:
    # Release builds of Codex refuse to create helper aliases beneath the system temp
    # directory. Use a fresh sibling of ~/.codex, never the user's actual config.
    parent = Path.home() if name == "codex" else None
    prefix = ".inferssd-codex-" if name == "codex" else "inferssd-claude-"
    directory = tempfile.TemporaryDirectory(prefix=prefix, dir=parent)
    home = Path(directory.name).absolute()
    original = home.lstat()
    try:
        yield home
    finally:
        try:
            directory.cleanup()
        except OSError as error:
            # A Windows sharing violation may outlast the job that held the file.
            # TemporaryDirectory.cleanup() detaches its finalizer even on failure.
            # Python 3.9 retries unlink as a recursive delete, masking a busy
            # file with NotADirectoryError. Only retry a confirmed sharing error.
            if isinstance(error, NotADirectoryError) and isinstance(error.__context__, OSError):
                error = error.__context__
            if sys.platform != "win32" or error.winerror not in (32, 33, 145):
                raise
            delays = (0.05, 0.1, 0.2, 0.4, 0.8)
            for delay in delays:
                time.sleep(delay)
                try:
                    if not os.path.samestat(original, home.lstat()):
                        raise RuntimeError("The temporary client directory was replaced.")
                    shutil.rmtree(home)
                except FileNotFoundError:
                    if home.exists():
                        raise
                except OSError as busy:
                    if busy.winerror not in (32, 33, 145) or delay == delays[-1]:
                        raise
                    continue
                break
