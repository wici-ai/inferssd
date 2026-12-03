"""The inferssd command: serve, cli and profile."""

from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Optional

from inferssd.app.command import add_commands as add_app_commands
from inferssd.app.command import run as run_app
from inferssd.configuration.settings import host_platform
from inferssd.launch.resources import executable, installed_resources, read_resources
from inferssd.machine.command import add_command as add_profile_command
from inferssd.machine.command import run as run_profile
from inferssd.version import line, report

NATIVE_LLAMA_TOOLS = (
    "batched-bench",
    "bench",
    "cvector-generator",
    "diffusion-cli",
    "export-lora",
    "fit-params",
    "gguf-split",
    "imatrix",
    "mtmd-cli",
    "mtmd-debug",
    "perplexity",
    "quantize",
    "tokenize",
    "tts",
)
MANAGED_LLAMA_COMMANDS = {
    "cli": "cli",
    "client": "cli",
    "complete": "cli",
    "completion": "cli",
    "serve": "serve",
    "server": "serve",
}


def utf8_output() -> None:
    """Write UTF-8 on Windows too, where the console code page may be a legacy one (GBK)."""
    if sys.platform == "win32":
        for stream in (sys.stdout, sys.stderr):
            if isinstance(stream, io.TextIOWrapper):
                stream.reconfigure(encoding="utf-8")


def run_llama(arguments: Sequence[str]) -> int:
    """Use the managed launcher for inference and the bundled executable for other tools."""
    if not arguments or list(arguments) in (["help"], ["-h"], ["--help"]):
        print(
            "usage: inferssd llama {"
            + ",".join((*MANAGED_LLAMA_COMMANDS, *NATIVE_LLAMA_TOOLS, "version"))
            + "} ..."
        )
        return 0
    tool, *options = arguments
    if tool in MANAGED_LLAMA_COMMANDS:
        return main([MANAGED_LLAMA_COMMANDS[tool], *options])
    if tool in ("version", "--version") and not options:
        tool, options = "server", ["--version"]
    if tool != "server" and tool not in NATIVE_LLAMA_TOOLS:
        raise ValueError(f"unknown or unsupported llama.cpp command {tool!r}; use llama help")
    descriptor = installed_resources()
    if not descriptor.is_file():
        raise ValueError("engine not installed; run the installer (see docs/quickstart.md)")
    server = Path(read_resources(descriptor).binary)
    platform = host_platform()
    binary = server if tool == "server" else server.with_name(executable(platform, "llama-" + tool))
    if not binary.is_file():
        raise ValueError(f"installed engine has no {binary.name}; reinstall the InferSSD package")
    argv = [str(binary), *options]
    if platform != "windows":
        os.execv(binary, argv)
    return subprocess.run(argv, check=False).returncode


def main(argv: Optional[Sequence[str]] = None) -> int:
    utf8_output()
    arguments = list(sys.argv[1:] if argv is None else argv)
    # The version, before any command: a line for people, or with --json every field for the app.
    if arguments and arguments[0] == "--version" and set(arguments[1:]) <= {"--json"}:
        value = report()
        print(json.dumps(value) if "--json" in arguments else line(value))
        return 0
    parser = argparse.ArgumentParser(description="Run large GGUF models from SSD")
    parser.add_argument(
        "--version",
        action="store_true",
        help="print the version and exit; --json gives every field",
    )
    parser.add_argument("--json", action="store_true", help=argparse.SUPPRESS)
    commands = parser.add_subparsers(dest="command", required=True)
    add_app_commands(commands)
    add_profile_command(commands)
    commands.add_parser(
        "llama", help="run a tool from the bundled engine with its native arguments"
    )
    if arguments[:1] == ["llama"]:
        try:
            return run_llama(arguments[1:])
        except KeyboardInterrupt:
            return 130
        except (OSError, ValueError, RuntimeError) as error:
            parser.exit(2, f"inferssd: {error}\n")
    args = parser.parse_args(arguments)
    if args.command == "profile":
        try:
            return run_profile(args)
        except (OSError, ValueError, RuntimeError) as error:
            parser.error(str(error))
    try:
        return run_app(args)
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"inferssd: {error}\n")
