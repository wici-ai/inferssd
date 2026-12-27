"""Immutable launch inputs, observations and ordered output events."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, cast

# The typed server launch offloads this many positions, including the output.
GPU_LAYERS = 99

# llama_split_prefix checks the full path. The absolute parent alone can supply the prefix.
_SPLIT_GGUF = re.compile(r"-[0-9]{5}-of-[0-9]{5}\.gguf\Z")


def preserve_file_symlink(path: Path) -> Path:
    """Resolve PATH's parent directories, keeping a file symlink only when its target loses naming.

    Resolves the expanded parent directory before appending the final basename so directory
    symlinks followed by ``..`` follow OS traversal semantics. When the final entry is a file
    symlink:
    - If the resolved target already carries a valid lowercase ``.gguf`` name (and split numbering
      ``-XXXXX-of-YYYYY.gguf`` whenever the link itself is split-numbered), resolve to the target
      so aliases, relocated ``--shard`` layouts, and updated revision links keep the canonical
      target shard set without mixing stale sibling links.
    - If the link provides lowercase ``.gguf`` or split numbering that the target lacks (such as
      Hugging Face cache links ``snapshots/<rev>/Model-00001-of-00005.gguf -> blobs/<hash>``),
      keep the link path so split discovery, ``--ssd-model-facts``, and the server see the
      expected GGUF and shard names.
    """
    expanded = path.expanduser()
    if not expanded.name or expanded.name in (".", ".."):
        return expanded.resolve()
    parent = expanded.parent if str(expanded.parent) else Path(".")
    candidate = parent.resolve() / expanded.name
    if not candidate.is_symlink():
        return candidate

    resolved = candidate.resolve()
    if _SPLIT_GGUF.search(candidate.name) is not None:
        return candidate if _SPLIT_GGUF.search(resolved.name) is None else resolved
    if candidate.name.endswith(".gguf") and not resolved.name.endswith(".gguf"):
        return candidate
    return resolved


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
