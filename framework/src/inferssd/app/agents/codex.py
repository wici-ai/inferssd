"""Configure Codex's Responses provider for one local session."""

from __future__ import annotations

from pathlib import Path
from typing import Optional


def prepare(
    home: Path, env: dict[str, str], model_id: str, port: int, *, n_ctx: Optional[int] = None
) -> list[str]:
    env["CODEX_HOME"] = str(home)
    base = f"http://127.0.0.1:{port}/v1"
    settings = f"""model_provider = "inferssd"
sandbox_mode = "read-only"
approval_policy = "on-request"
web_search = "disabled"

[model_providers.inferssd]
name = "InferSSD"
base_url = "{base}"
wire_api = "responses"
requires_openai_auth = false
"""
    # Trusted project settings take priority over user TOML. Pin the provider and the
    # session constraints. Do not sync a marketplace into a disposable client home.
    args = [
        "--model",
        model_id,
        "--sandbox",
        "read-only",
        "--ask-for-approval",
        "on-request",
        "-c",
        'web_search="disabled"',
        "-c",
        'model_provider="inferssd"',
        "-c",
        f'model_providers.inferssd.base_url="{base}"',
        "-c",
        "features.plugins=false",
        "-c",
        "check_for_update_on_startup=false",
    ]
    if type(n_ctx) is int and n_ctx > 0:
        settings = f"model_context_window = {n_ctx}\n" + settings
        args.extend(["-c", f"model_context_window={n_ctx}"])
    (home / "config.toml").write_text(settings, encoding="utf-8")
    return args
