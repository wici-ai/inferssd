"""Interactive and single-turn chat over a pinned local model service."""

from __future__ import annotations

import sys
from http.client import HTTPException
from typing import Optional

from inferssd.app import service
from inferssd.app.chat import stream_answer

HELP = """\
/help           show commands
/status         show the connected model and context limit
/clear, /reset  forget this conversation
/retry          replace the last successful answer
/exit, /quit    close this session"""


def status(ref: service.ServiceRef) -> None:
    ownership = "temporary" if ref.owned else "attached"
    state = "sleeping" if ref.is_sleeping else "ready"
    print(
        f"{ref.model_id} at {ref.host}:{ref.port} ({ownership}, {state})"
        f" | context per slot: {ref.n_ctx or 'unknown'}",
        file=sys.stderr,
    )


def run(ref: service.ServiceRef, prompt: Optional[str], max_tokens: int) -> int:
    history: list[dict[str, str]] = []
    if prompt is None:
        status(ref)
        print("Enter a message or /help for commands.", file=sys.stderr)
    while True:
        if prompt is None:
            print("\n> ", end="", file=sys.stderr, flush=True)
            try:
                text = input()
            except EOFError:
                print(file=sys.stderr)
                return 0
            command = text.strip()
            if not command:
                continue
            if command in ("/exit", "/quit"):
                return 0
            if command == "/help":
                print(HELP, file=sys.stderr)
                continue
            if command == "/status":
                status(service.verify(ref))
                continue
            if command in ("/clear", "/reset"):
                history.clear()
                continue
            retry = command == "/retry"
            if retry and not history:
                print("No answer to retry.", file=sys.stderr)
                continue
        else:
            # A literal single-turn prompt never runs an interactive command.
            text, retry = prompt, False

        messages = history[:-1] if retry else [*history, {"role": "user", "content": text}]
        try:
            with service.post(
                ref, {"messages": messages, "stream": True, "max_tokens": max_tokens}
            ) as response:
                answer = stream_answer(response)
        except (service.ServiceError, BrokenPipeError):
            raise
        except (OSError, ValueError, RuntimeError, HTTPException) as error:
            print(f"\nAnswer incomplete: {error}", file=sys.stderr)
            if prompt is not None:
                return 1
            # Interrupted streams can also mean the listener disappeared mid-answer.
            service.check_process(ref)
            continue
        if prompt is not None:
            return 0
        history = [*messages, {"role": "assistant", "content": answer}]
