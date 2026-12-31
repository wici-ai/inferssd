"""A numbered local model menu for interactive clients."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Union

from inferssd.app.local_models import ModelOption, display
from inferssd.launch.types import preserve_file_symlink

if TYPE_CHECKING:
    from inferssd.app.service import ServiceRef


def pick(
    services: Sequence[ServiceRef], models: Sequence[ModelOption], root: Path
) -> Union[ServiceRef, Path, None]:
    """Offer verified services first. The caller checks the terminal and owns the launch."""
    root = root.expanduser().absolute()
    choices: dict[str, Union[ServiceRef, ModelOption]] = {}
    loaded = set()
    for service in sorted(services, key=lambda item: item.port):
        number = str(len(choices) + 1)
        choices[number] = service
        loaded.add(service.model_path)
        status = "sleeping, wakes on first request" if service.is_sleeping else "running"
        print(
            f"  {number}  [{status}] {display(service.model_id)}  127.0.0.1:{service.port}"
            "  (keeps running after exit)",
            file=sys.stderr,
        )
    for model in models:
        # Compare the same path the launcher would send to the server.
        if loaded and preserve_file_symlink(root / model.model[0]) in loaded:
            continue
        number = str(len(choices) + 1)
        choices[number] = model
        hint = "  (stop the running service first)" if services else ""
        print(f"  {number}  [local] {model.description()}{hint}", file=sys.stderr)

    if not choices:
        raise RuntimeError(
            f"no local models found in {display(str(root))}. "
            "Use -m FILE for a local GGUF or -hf OWNER/REPO to download one."
        )

    while True:
        print("Select a model [1], or q to quit > ", end="", file=sys.stderr, flush=True)
        try:
            reply = input().strip()
        except EOFError:
            print(file=sys.stderr)
            return None
        if reply.lower() == "q":
            return None
        choice = choices.get(reply or "1")
        if isinstance(choice, ModelOption):
            return choice.first_shard(root)
        if choice is not None:
            return choice
        print("Enter a number shown above, or q.", file=sys.stderr)
