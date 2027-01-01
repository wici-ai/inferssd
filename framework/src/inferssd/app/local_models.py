"""Offline discovery of the main GGUF sets under a model directory."""

from __future__ import annotations

import errno
import json
import os
import stat
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

from inferssd.app import hub


@dataclass(frozen=True)
class ModelOption:
    """All paths are relative to the scan root, with the first shard first."""

    model: list[str]
    quant: str
    bytes: int
    projector: list[str]

    def description(self) -> str:
        parts = [self.quant or "unknown", _size(self.bytes)]
        if len(self.model) > 1:
            parts.append(f"{len(self.model)} shards")
        text = f"{display(self.model[0])}  ({', '.join(parts)})"
        if self.projector:
            text += f"  --mmproj {display(self.projector[0])}"
        return text

    def first_shard(self, root: Path) -> Path:
        """Recheck the set after the menu wait, retaining links to Hub blobs by name."""
        root = root.expanduser().absolute()
        for name in self.model:
            path = root / name
            if not path.is_file():
                raise RuntimeError(f"model shard is no longer available: {display(str(path))}")
        return root / self.model[0]


def display(text: str) -> str:
    """Keep filenames and model labels on a single terminal line."""
    return text if text.isprintable() else repr(text)


def _size(size: int) -> str:
    for unit, scale in (("GiB", 1 << 30), ("MiB", 1 << 20), ("KiB", 1 << 10)):
        if size >= scale:
            return f"{size / scale:.1f} {unit}"
    return f"{size} B"


def _directory(info: os.stat_result) -> bool:
    # A Windows junction looks like a directory even with lstat on Python 3.9.
    return stat.S_ISDIR(info.st_mode) and not (
        sys.platform == "win32" and info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def _inventory(root: Path) -> dict[str, dict[str, int]]:
    """Treat each top-level folder as one repository and loose files as a separate set."""
    groups: dict[str, dict[str, int]] = {}
    pending = [root]
    while pending:
        directory = pending.pop()
        for path in directory.iterdir():
            if path.name in (".cache", ".git", ".incomplete", "__pycache__"):
                continue
            info = path.lstat()
            if _directory(info):
                pending.append(path)
                continue
            if not path.name.endswith(".gguf"):
                continue
            if stat.S_ISLNK(info.st_mode):
                try:
                    info = path.stat()
                except OSError as error:
                    if error.errno not in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP):
                        raise
                    continue  # A dangling link is not a downloaded shard.
            if stat.S_ISREG(info.st_mode) and info.st_size:
                relative = path.relative_to(root)
                prefix = "" if directory == root else relative.parts[0] + "/"
                name = relative.as_posix().removeprefix(prefix)
                groups.setdefault(prefix, {})[name] = info.st_size
    return groups


def list_models(root: Path, binary: str, *, explicit: bool = False) -> list[ModelOption]:
    """Use the engine's filename rules without opening a model or contacting the Hub."""
    root = root.expanduser().absolute()
    try:
        try:
            info = root.lstat()
        except FileNotFoundError:
            if not explicit:
                return []
            raise
        if not _directory(info):
            raise RuntimeError(f"expected a regular model directory at {display(str(root))}")
        groups = _inventory(root)
        result = []
        for prefix, sizes in sorted(groups.items()):
            listing = hub.native_options(binary, sorted(sizes))
            for option in listing["options"]:
                # native_options validates the schema and membership in this exact listing.
                files = cast(list[str], option["model"])
                projector = cast(list[str], option["projector"])
                result.append(
                    ModelOption(
                        model=[prefix + name for name in files],
                        quant=cast(str, option["quant"]),
                        bytes=sum(sizes[name] for name in files),
                        projector=[prefix + name for name in projector],
                    )
                )
        return sorted(result, key=lambda item: item.model[0])
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        raise RuntimeError(f"cannot list models in {display(str(root))}: {error}") from error


def print_models(models: list[ModelOption], as_json: bool) -> None:
    if as_json:
        data = {"schema_version": 1, "models": [asdict(model) for model in models]}
        print(json.dumps(data, separators=(",", ":")))
    elif models:
        for model in models:
            print(model.description())
    else:
        print("No local models found.")
