"""Point this Claude Code process at the local Messages endpoint."""

from __future__ import annotations

from pathlib import Path
from typing import Optional


def prepare(
    home: Path, env: dict[str, str], model_id: str, port: int, *, n_ctx: Optional[int] = None
) -> list[str]:
    env.update(
        CLAUDE_CONFIG_DIR=str(home),
        ANTHROPIC_BASE_URL=f"http://127.0.0.1:{port}",
        ANTHROPIC_AUTH_TOKEN="inferssd-local",
        CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
    )
    if type(n_ctx) is int and n_ctx > 0:
        env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] = str(n_ctx)
    return [
        "--model",
        model_id,
        "--permission-mode",
        "default",
        "--setting-sources",
        "user",
        "--strict-mcp-config",
    ]
