"""Immutable launch inputs, observations and ordered output events."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, cast

# The typed server launch offloads this many positions, including the output.
GPU_LAYERS = 99

_SPLIT_GGUF = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


def _split_sibling_count(directory: Path, prefix: str, total_text: str) -> int:
    total = int(total_text)
    if total < 2:
        return 1
    return sum(
        (directory / f"{prefix}-{index:05d}-of-{total_text}.gguf").is_file()
        for index in range(1, total + 1)
    )


def preserve_file_symlink(path: Path) -> Path:
    """Resolve PATH's parent directories while keeping a file symlink when it owns the split set.

    Resolves the expanded parent directory before appending the final basename so directory
    symlinks followed by ``..`` (for example ``current/../m.gguf``) follow POSIX traversal.
    When the final entry is a file symlink:
    - Hugging Face snapshot links (``snapshots/<rev>/Model-00001-of-00005.gguf -> blobs/<hash>``)
      retain the symlink path because the target blob lacks split numbering and ``.gguf`` naming.
    - Alias links pointing to a numbered split target whose sibling shards live beside the target
      (for example ``active.gguf -> models/Model-00001-of-00002.gguf``, or a single-shard link
      whose sibling shards exist only beside the target) resolve to the target so split-shard
      discovery in profiling, ``--ssd-model-facts``, and the server sees the full shard set.
    """
    expanded = path.expanduser()
    if not expanded.name or expanded.name in (".", ".."):
        return expanded.resolve()
    parent = expanded.parent if str(expanded.parent) else Path(".")
    candidate = parent.resolve() / expanded.name
    if not candidate.is_symlink():
        return candidate

    resolved = candidate.resolve()
    cand_split = _SPLIT_GGUF.match(candidate.name)
    res_split = _SPLIT_GGUF.match(resolved.name)
    if res_split is not None:
        if cand_split is None:
            return resolved
        cand_count = _split_sibling_count(
            candidate.parent, cand_split.group(1), cand_split.group(3)
        )
        res_count = _split_sibling_count(resolved.parent, res_split.group(1), res_split.group(3))
        if res_count > cand_count:
            return resolved
    return candidate


@dataclass(frozen=True)
class LaunchInput:
    repo: str
    environment: tuple[tuple[str, str], ...]
    extra: tuple[str, ...] = ()
    profile: str = "muse"
    mode: str = "server"


@dataclass(frozen=True)
class Threads:
    """The server's ggml CPU threadpools: decode -t, batch -tb and strict -C/-Cb CPUs.

    An unset count keeps the server default and an unset batch count follows decode.
    The CPU set pins one thread per CPU in both pools; empty leaves them unpinned.
    The decode CPU set instead pins the decode pool alone (strict -C) and leaves
    the batch pool unpinned; it excludes a CPU set for both pools.
    """

    decode: Optional[int] = None
    batch: Optional[int] = None
    cpus: tuple[int, ...] = ()
    decode_cpus: tuple[int, ...] = ()


@dataclass(frozen=True)
class Fact:
    name: str
    arguments: tuple[str, ...] = ()
    occurrence: int = 0


@dataclass(frozen=True)
class Reply:
    value: object = None
    stdout: str = ""
    stderr: str = ""
    code: int = 0


@dataclass(frozen=True)
class Output:
    channel: str
    text: str


@dataclass(frozen=True)
class Resolution:
    argv: tuple[str, ...]
    assigned_environment: tuple[tuple[str, str], ...]
    effective_environment: tuple[tuple[str, str], ...]
    scope: tuple[str, ...]
    outputs: tuple[Output, ...]
    observations: tuple[Fact, ...]
    needed: Optional[Fact]
    code: Optional[int]


class AwaitFact(Exception):
    def __init__(self, fact: Fact):
        self.fact = fact


class Finished(Exception):
    def __init__(self, code: int):
        self.code = code


class State:
    def __init__(self, inputs: LaunchInput, facts: Mapping[Fact, Reply]):
        self.inputs = inputs
        self.facts = facts
        self.env = dict(inputs.environment)
        self.outputs: list[Output] = []
        self.observations: list[Fact] = []
        self.argv: list[str] = []
        self.assigned: list[tuple[str, str]] = []
        self.scope: list[str] = []

    def ask(self, name: str, *arguments: str) -> Reply:
        occurrence = sum(f.name == name and f.arguments == arguments for f in self.observations)
        fact = Fact(name, arguments, occurrence)
        self.observations.append(fact)
        if fact not in self.facts:
            raise AwaitFact(fact)
        return self.facts[fact]

    def value(self, name: str, *arguments: str) -> object:
        return self.ask(name, *arguments).value

    def text(self, name: str, *arguments: str) -> str:
        return cast(str, self.value(name, *arguments))

    def emit(self, text: str, channel: str = "stdout") -> None:
        self.outputs.append(Output(channel, text))

    def error(self, text: str, code: int = 1, *, append_status: bool = False) -> None:
        self.emit(text + (f" {code}" if append_status else "") + "\n", "stderr")
        raise Finished(code)

    def metadata(self, name: str, *arguments: str) -> Reply:
        reply = self.ask(name, *arguments)
        if reply.stderr:
            self.emit(reply.stderr, "stderr")
        return reply

    def finish(self, code: Optional[int], needed: Optional[Fact] = None) -> Resolution:
        effective = dict(self.env)
        effective.update(self.assigned)
        return Resolution(
            tuple(self.argv),
            tuple(self.assigned),
            tuple(effective.items()),
            tuple(self.scope),
            tuple(self.outputs),
            tuple(self.observations),
            needed,
            code,
        )
