"""Find coding clients without running code from the project or probing login state."""

from __future__ import annotations

import json
import os
import re
import stat
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from inferssd.platform.windows import win32


@dataclass(frozen=True)
class Client:
    name: str
    path: Path
    node: Optional[Path] = None
    version: Optional[str] = None

    def command(self) -> list[str]:
        return ([str(self.node)] if self.node is not None else []) + [str(self.path)]


def _in_project(directory: Path) -> bool:
    cwd = Path.cwd().resolve()
    # Starting from home or a drive root must not hide global installs such as ~/.local/bin.
    return directory == cwd or (
        cwd in directory.parents and cwd != cwd.parent and cwd != Path.home().resolve()
    )


def directories() -> list[Path]:
    """Use explicit absolute PATH entries. Never search the current checkout implicitly."""
    result: list[Path] = []
    for item in os.environ.get("PATH", "").split(os.pathsep):
        path = Path(item.strip('"') if sys.platform == "win32" else item)
        if not path.is_absolute():
            continue
        try:
            if _in_project(path):
                continue
            path = path.resolve(strict=True)
            if _in_project(path) or not path.is_dir():
                continue
            if sys.platform != "win32" and path.stat().st_mode & stat.S_IWOTH:
                continue
        except (OSError, RuntimeError, ValueError):
            continue
        if path not in result:
            result.append(path)
    return result


def _executable(path: Path, *, windows: bool) -> Optional[Path]:
    try:
        binary = path.resolve(strict=True)
        if _in_project(binary.parent):
            return None
        if windows and binary.suffix.lower() != ".exe":
            return None
        if not binary.is_file() or not os.access(binary, os.X_OK):
            return None
        if windows and not win32.is_windows_executable(str(binary)):
            return None
        return binary
    except (OSError, RuntimeError, ValueError):
        return None


def _npm_client(name: str, root: Path, paths: list[Path]) -> Optional[Client]:
    # The .cmd is a location hint only. A batch file can invoke cmd.exe even with shell=False.
    package, entry = (
        ("@openai/codex", "bin/codex.js")
        if name == "codex"
        else ("@anthropic-ai/claude-code", "bin/claude.exe")
    )
    try:
        base = root / "node_modules" / package
        manifest = base / "package.json"
        binary = base / entry
        # Refuse redirected packages, manifests and bins, including NTFS junctions.
        if manifest.resolve(strict=True) != manifest or binary.resolve(strict=True) != binary:
            return None
        if not manifest.is_file() or not binary.is_file():
            return None
        meta = json.loads(manifest.read_text(encoding="utf-8"))
        if not isinstance(meta, dict) or meta.get("name") != package:
            return None
        bins = meta.get("bin")
        if not isinstance(bins, dict) or bins.get(name) != entry:
            return None
        version = meta.get("version")
        if not isinstance(version, str) or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
            version = None
        if name == "claude":
            if _executable(binary, windows=True) is not None:
                return Client(name, binary, version=version)
        else:
            for directory in [root, *paths]:
                node = _executable(directory / "node.exe", windows=True)
                if node is not None:
                    return Client(name, binary, node=node, version=version)
    except (OSError, RuntimeError, ValueError):
        return None
    return None


def resolve_client(name: str) -> Client:
    if name not in ("codex", "claude"):
        raise RuntimeError("Choose a supported client: codex or claude")
    windows = sys.platform == "win32"
    paths = directories()
    for directory in paths:
        path = _executable(directory / (name + ".exe" if windows else name), windows=windows)
        if path is not None:
            return Client(name, path)
    if windows:
        for directory in paths:
            if (directory / (name + ".cmd")).is_file():
                client = _npm_client(name, directory, paths)
                if client is not None:
                    return client
    label = "Codex CLI" if name == "codex" else "Claude Code"
    command = name + ".exe" if windows else name
    raise RuntimeError(
        f"Could not find a trusted {label} launcher. Install {label} and add the folder "
        f"containing {command} to PATH outside the working directory."
    )
