"""Friendly commands that prepare inputs for the existing owned launcher."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from inferssd.app.hub import download, native_options
from inferssd.configuration.settings import host_platform, parse, schema
from inferssd.launch import typed_command
from inferssd.launch.resources import (
    EngineResources,
    data_directory,
    installed_resources,
    read_resources,
)
from inferssd.launch.typed import (
    LOOPBACK,
    LaunchSpec,
    connect_host,
    gpu_arguments,
    listen_host,
    reject_mmproj_conflicts,
)
from inferssd.platform.captured_command import run_captured
from inferssd.platform.host import acquire_lock
from inferssd.platform.resources import scope_memory
from inferssd.platform.windows import win32

if TYPE_CHECKING:
    from inferssd.app.agents import Client
    from inferssd.app.service import ServiceRef


def _filename(value: str) -> str:
    # Validate before Path turns an empty argument into the current directory.
    if not value.strip() or value.startswith("-"):
        raise argparse.ArgumentTypeError("expected a path (use ./ for names starting with '-')")
    return value


def _path(value: str) -> Path:
    return Path(_filename(value))


def _shards(value: str) -> str:
    # Match the server's CSV syntax, including quoted paths containing commas.
    try:
        names = next(csv.reader([value], strict=True))
    except csv.Error as error:
        raise argparse.ArgumentTypeError(
            "expected a comma-separated list of shard paths"
        ) from error
    if not names:
        raise argparse.ArgumentTypeError("expected at least one shard path")
    for name in names:
        _filename(name)
    return value


def add_commands(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    setting_names = ", ".join(schema()["properties"])
    descriptions = {
        "chat": "chat with a running local model or choose a GGUF",
        "cli": "load a GGUF and chat in the terminal",
        "serve": "load a GGUF and start the OpenAI-compatible API",
    }
    for mode, description in descriptions.items():
        parser = commands.add_parser(
            mode,
            help=description,
            description=description,
            epilog=f"Typed settings for --set: {setting_names}.",
        )
        _launch_options(parser, mode)

    models = commands.add_parser("models", help="list offline GGUF model sets")
    models.add_argument(
        "--model-dir", type=_path, help="scan this directory instead of the local model store"
    )
    models.add_argument("--resources", type=_path, help="engine descriptor of a source build")
    models.add_argument("--json", action="store_true", help="print one JSON object")
    models.set_defaults(usage_error=models.error)

    clients = ("codex", "claude")
    doctor = commands.add_parser("doctor", help="check the local engine, models and service")
    doctor.add_argument("--resources", type=_path, help="engine descriptor of a source build")
    doctor.add_argument("--json", action="store_true", help="print one JSON object")
    doctor.add_argument("--agent", choices=clients, help="require this client and a ready service")
    doctor.add_argument("--port", type=int, help="require a service at this port")
    doctor.set_defaults(usage_error=doctor.error)

    start = commands.add_parser("start", help="run an installed coding client on a local model")
    agents = start.add_subparsers(dest="client", required=True)
    for name in ("codex",):
        client = agents.add_parser(name, help=f"start {name} in the current directory")
        _launch_options(client, "start")

    options = commands.add_parser(
        "model-options",
        help="list the models a folder's or repository's GGUF files hold, as JSON",
        description="Read the names of one folder's or repository's files and print each model "
        "they hold, with its files, the tag that selects it and its vision projector, and their "
        "draft-role files (see docs/reference/model-options.md).",
    )
    options.add_argument(
        "listing",
        help='a JSON file {"files": [NAME, ...]} naming the files relative to the folder or '
        "repository, or - for standard input",
    )
    options.add_argument(
        "--resources",
        type=Path,
        help="engine descriptor of a source build (the installer sets this)",
    )


def _launch_options(parser: argparse.ArgumentParser, mode: str) -> None:
    legacy = mode in ("cli", "serve")
    path_type = Path if legacy else _path
    source = parser.add_mutually_exclusive_group(required=legacy)
    source.add_argument("-hf", "-hfr", "--hf-repo", help="Hugging Face repository[:quantization]")
    source.add_argument(
        "-m", "--model", type=path_type, help="local first GGUF shard (no download)"
    )
    if not legacy:
        source.add_argument(
            "--attach",
            action="store_true",
            help="require an existing local InferSSD serve (default port 8080)",
        )
        parser.set_defaults(usage_error=parser.error)
    parser.add_argument("-hff", "--hf-file", help="exact GGUF path inside the Hugging Face repo")
    parser.add_argument(
        "--ple",
        "--shard",
        dest="shards",
        type=str if legacy else _shards,
        action="append",
        default=[],
        metavar="FNAME,...",
        help="extra GGUF shards of the model, comma separated, repeatable: a per-layer "
        "embedding table kept apart from the model, say",
    )
    parser.add_argument(
        "-mm",
        "--mmproj",
        type=path_type,
        metavar="PATH",
        help="multimodal projector GGUF for image or audio input",
    )
    parser.add_argument(
        "--draft-model",
        type=str if legacy else _filename,
        metavar="PATH|off",
        help=(
            "external paired draft GGUF (DSpark / DFlash2 / DFlash), "
            "or 'off' to disable automatic drafting"
        ),
    )
    parser.add_argument(
        "--revision", default="main" if legacy else None, help="Hugging Face revision"
    )
    parser.add_argument(
        "--model-dir", type=path_type, default=data_directory() / "models" if legacy else None
    )
    parser.add_argument(
        "--resources",
        type=path_type,
        help="engine descriptor of a source build (the installer sets this)",
    )
    if mode == "serve":
        parser.add_argument(
            "--host",
            default=LOOPBACK,
            help="IPv4 address to listen on: 127.0.0.1 (default) is this machine only; "
            "0.0.0.0 also accepts other devices on your network",
        )
    typed_command.gpu_options(parser)
    parser.add_argument(
        "--port",
        type=int,
        default=8080 if legacy else None,
        help="local port (default 8080 for launch or --attach)",
    )
    parser.add_argument(
        "--context",
        type=int,
        help="context in tokens (default: the largest multiple of 8192, up to the model's "
        "trained context, that memory holds when full)",
    )
    parser.add_argument(
        "--settings",
        type=path_type,
        help="typed settings file (see docs/reference/configuration.md)",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override one setting; repeat for more",
    )
    parser.add_argument("--machine", type=path_type, help=argparse.SUPPRESS)
    parser.add_argument("--reprofile", action="store_true")
    parser.add_argument(
        "--prompt-cache-mib",
        type=int,
        metavar="N",
        help="size limit of each model's prompt cache on disk, in MiB",
    )
    parser.add_argument(
        "--layer-events",
        action="store_true",
        help="record the engine's event for each layer in the run's events file, for "
        "measuring; left out by default, since a server left running writes them without end",
    )
    if mode in ("cli", "chat"):
        parser.add_argument("-p", "--prompt", help="answer one prompt and exit")
        parser.add_argument("-n", "--max-tokens", type=int, default=512)


def physical_memory() -> int:
    if sys.platform == "win32":
        return win32.system_memory()["physical_total_bytes"]
    if sys.platform == "darwin":
        result = run_captured(["sysctl", "-n", "hw.memsize"], timeout=10)
        result.check_returncode()
        return int(result.stdout)
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemTotal:"):
            return int(line.split()[1]) * 1024
    raise ValueError("cannot read system RAM; provide --runtime-policy")


# Present when systemd is the init system, the test sd_booted() makes.
SYSTEMD = "/run/systemd/system"


def memory_budget() -> int:
    """The machine's memory, or in a container the container's memory limit.

    Without systemd as the init system, as in a container, a launch runs in the cgroup it starts
    in (docs/getting-started/docker.md), so a finite memory.max there is the budget. The launch
    refuses a cgroup without one, or one that allows swap.
    """
    if sys.platform == "linux" and not Path(SYSTEMD).exists():
        limit, _ = scope_memory(lambda path: Path(path).read_text())
        if limit.isdigit():
            return int(limit)
    return physical_memory()


def default_policy(state: Path) -> dict[str, object]:
    """The whole machine (or container): the engine uses what is available and keeps its own
    margin."""
    return {
        "platform": host_platform(),
        "lock_path": str(state / "runtime.lock"),
        "stop_path": str(state / "runtime.stop"),
        "memory_budget_bytes": memory_budget(),
        "minimum_memlock_bytes": 0,
        "cleanup_seconds": 30,
    }


def deployment_for(resources: Path) -> EngineResources:
    if not resources.is_file():
        raise ValueError(
            "engine not installed; run the installer (see docs/getting-started/quickstart.md) "
            "or pass --resources FILE"
        )
    deployment = read_resources(resources)
    if deployment.platform is not None and deployment.platform != host_platform():
        raise ValueError("engine resources target a different platform")
    if not Path(deployment.binary).is_file() or not os.access(deployment.binary, os.X_OK):
        raise ValueError("engine server is missing or not executable; rerun the installer")
    return deployment


def model_options(args: argparse.Namespace) -> int:
    # JSON is UTF-8 from a file or a pipe alike, whatever text encoding the process gives stdin.
    if args.listing == "-":
        stdin = getattr(sys.stdin, "buffer", None)
        text = stdin.read().decode("utf-8") if stdin is not None else sys.stdin.read()
        listing = json.loads(text)
    else:
        listing = json.loads(Path(args.listing).read_text(encoding="utf-8"))
    files = listing.get("files") if isinstance(listing, dict) else None
    if not isinstance(files, list) or any(not isinstance(name, str) for name in files):
        raise ValueError('the listing must be a JSON object {"files": [NAME, ...]}')
    resources = args.resources or installed_resources()
    if not resources.is_file():
        raise ValueError("engine not installed; run the installer or pass --resources FILE")
    answer = native_options(read_resources(resources).binary, files)
    print(json.dumps(answer, separators=(",", ":")))
    return 0


def run(args: argparse.Namespace) -> int:
    if args.command == "model-options":
        return model_options(args)
    if args.command == "models":
        from inferssd.app.local_models import list_models, print_models

        engine = deployment_for(args.resources or installed_resources())
        root = (args.model_dir or data_directory() / "models").expanduser().absolute()
        print_models(
            list_models(root, engine.binary, explicit=args.model_dir is not None), args.json
        )
        return 0
    if args.command == "doctor":
        from inferssd.app.doctor import diagnose

        if args.port is not None and not 1 <= args.port <= 65535:
            args.usage_error("--port must be 1..65535")
        return diagnose(args.resources or installed_resources(), args.port, args.agent, args.json)
    if args.command in ("chat", "start"):
        return _select(args)
    return _launch(args)


def _validate(args: argparse.Namespace) -> bool:
    """Check explicit loading options before adding defaults, probing or launching."""
    from inferssd.app import hub

    error = args.usage_error
    if args.port is not None and not 1 <= args.port <= 65535:
        error("--port must be 1..65535")
    if args.context is not None and args.context < 1:
        error("--context must be positive")
    if args.machine and args.reprofile:
        error("choose --machine or --reprofile")
    if args.prompt_cache_mib is not None and args.prompt_cache_mib < 1:
        error("--prompt-cache-mib must be positive")
    if args.hf_repo is None and (args.hf_file is not None or args.revision is not None):
        error("--hf-file and --revision require --hf-repo")
    if args.revision is not None and not args.revision.strip():
        error("--revision requires a nonempty revision")
    try:
        gpu_arguments(
            LaunchSpec(
                str(args.model or args.hf_repo or ""),
                args.port or 8080,
                main_gpu=args.main_gpu,
                split_mode=args.split_mode,
                tensor_split=args.tensor_split,
            )
        )
        if args.hf_repo is not None:
            hub.selection(args.hf_repo)
        if args.hf_file is not None:
            hub.check_filename(args.hf_file)
    except ValueError as exc:
        error(str(exc))
    configure = bool(
        args.shards
        or args.overrides
        or args.reprofile
        or args.layer_events
        or any(
            x is not None
            for x in (
                args.context,
                args.settings,
                args.mmproj,
                args.draft_model,
                args.resources,
                args.main_gpu,
                args.split_mode,
                args.tensor_split,
                args.machine,
                args.prompt_cache_mib,
            )
        )
    )
    if args.attach and (configure or args.model_dir is not None):
        error("--attach cannot change model loading options")
    if args.settings is not None or args.overrides:
        try:
            # Validate before downloading. The launcher reads the file again to apply it
            # and emit the authoritative warnings and receipt.
            parse(
                args.settings.read_text(encoding="utf-8") if args.settings else None,
                str(args.settings or ""),
                overrides=typed_command.setting_overrides(args.overrides),
                platform=host_platform(),
                warn=lambda _: None,
            )
        except ValueError as exc:
            error(str(exc))
    if args.command == "chat":
        if args.max_tokens < 1:
            error("--max-tokens must be positive")
        if args.prompt is not None:
            if not (args.attach or args.model or args.hf_repo):
                error("--prompt requires -m, -hf or --attach")
            return configure
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        error(
            "an interactive terminal is required"
            + (
                "; use -p with -m, -hf or --attach for a single answer"
                if args.command == "chat"
                else ""
            )
        )
    return configure


def _available(port: int) -> None:
    """Fail before a download on a known conflict. The launcher owns the final lease."""
    state = data_directory() / "state"
    if (state / "runtime.stop").exists():
        raise RuntimeError("A stop request is active. Check the existing service before starting.")
    lock = state / "runtime.lock"
    if lock.exists():
        try:
            os.close(acquire_lock(str(lock)))
        except BlockingIOError as error:
            raise RuntimeError(
                "Device in use. Stop the active service in its own terminal or use --attach."
            ) from error
    from inferssd.engine.core import NativeEffects

    if NativeEffects(LOOPBACK).port_busy(port):
        raise RuntimeError(f"Local port {port} is already in use.")


def _use_service(args: argparse.Namespace, ref: ServiceRef, client: Optional[Client]) -> int:
    from inferssd.app import service, session

    if client is None:
        return session.run(ref, args.prompt, args.max_tokens)
    from inferssd.app.agents import run_client

    current = service.verify(ref)
    session.status(current)
    return run_client(
        client,
        current.model_id,
        current.port,
        lambda: service.check_process(current),
        n_ctx=current.n_ctx,
    )


def _select(args: argparse.Namespace) -> int:
    from inferssd.app import service
    from inferssd.app.agents import resolve_client
    from inferssd.app.local_models import list_models
    from inferssd.app.picker import pick

    configure = _validate(args)
    client = resolve_client(args.client) if args.command == "start" else None
    if args.attach:
        return _use_service(args, service.attach(args.port or 8080), client)

    if args.model is None and args.hf_repo is None:
        services = [] if configure else service.discover(args.port)
        if client is not None and len(services) == 1:
            return _use_service(args, services[0], client)
        root = (args.model_dir or data_directory() / "models").expanduser().absolute()
        try:
            engine = deployment_for(args.resources or installed_resources())
            models = list_models(root, engine.binary, explicit=args.model_dir is not None)
        except (OSError, ValueError, RuntimeError) as error:
            if not services:
                raise
            print(f"Local models unavailable: {error}", file=sys.stderr)
            models = []
        choice = pick(services, models, root)
        if choice is None:
            return 0
        if not isinstance(choice, Path):
            return _use_service(args, service.verify(choice), client)
        if services:
            raise RuntimeError(
                "Stop the running service in its own terminal before changing models."
            )
        args.model = choice

    args.port = args.port or 8080
    args.revision = args.revision if args.revision is not None else "main"
    args.model_dir = args.model_dir or data_directory() / "models"
    if args.hf_repo is not None:
        destination = args.model_dir.expanduser()
        if destination.exists() and not destination.is_dir():
            raise RuntimeError(f"model download destination is not a directory: {destination}")
    if args.draft_model is not None and args.draft_model.lower() != "off":
        if not Path(args.draft_model).expanduser().is_file():
            raise RuntimeError(f"draft model file does not exist: {args.draft_model}")
    if args.machine is not None and not args.machine.is_file():
        raise RuntimeError(f"machine profile does not exist: {args.machine}")
    _available(args.port)
    return _launch(args, client)


def _launch(args: argparse.Namespace, client: Optional[Client] = None) -> int:
    from inferssd.app.chat import chat
    from inferssd.engine.command import run_native

    if not 1 <= args.port <= 65535 or (args.context is not None and args.context < 1):
        raise ValueError("port must be 1..65535; context must be positive")
    # Terminal chat talks to its own server, so only serve listens beyond this machine.
    host = listen_host(args.host) if args.command == "serve" else LOOPBACK
    if args.command == "cli" and args.max_tokens < 1:
        raise ValueError("max-tokens must be positive")
    if args.machine and args.reprofile:
        raise ValueError("choose --machine or --reprofile")
    if args.hf_file is not None and not args.hf_repo:
        raise ValueError("--hf-file requires --hf-repo")
    mmproj: Optional[Path] = None
    if args.mmproj is not None:
        mmproj = args.mmproj.expanduser().absolute()
        if not mmproj.is_file():
            raise ValueError(f"mmproj file does not exist: {mmproj}")
        reject_mmproj_conflicts((), os.environ, platform=host_platform())
    resources = args.resources or installed_resources()
    deployment = deployment_for(resources)
    state = (data_directory() / "state").resolve()
    state.mkdir(parents=True, exist_ok=True)
    policy_path = state / ("policy-" + uuid.uuid4().hex + ".json")
    if args.hf_repo:
        # Only load a multimodal projector when explicitly passed via --mmproj, so text-only -hf
        # launches stay unchanged.
        model = download(
            args.hf_repo,
            args.revision,
            args.model_dir.expanduser().resolve(),
            binary=deployment.binary,
            filename=args.hf_file or "",
            auto_projector=False,
        ).model
    else:
        # Hugging Face snapshot symlinks point to content-addressed blobs. Keep
        # the supplied filename so the loader can find its numbered siblings.
        model = args.model.expanduser().absolute()
        if not model.is_file():
            raise ValueError(f"model file does not exist: {model}")
    policy = default_policy(state)
    # Keep the policy alongside launch receipts for reproducibility.
    policy_path.write_text(json.dumps(policy, indent=2) + "\n", encoding="utf-8")
    parser = argparse.ArgumentParser()
    typed_command.add_command(parser.add_subparsers(dest="command", required=True))
    command = [
        "launch",
        "--execute",
        "--resources",
        str(resources.resolve()),
        "--runtime-policy",
        str(policy_path),
        "--model",
        str(model),
        "--host",
        host,
        "--port",
        str(args.port),
        "--output-dir",
        str(state / "runs" / uuid.uuid4().hex),
    ]
    # Pass each value with its option. Path("./-file") becomes "-file", and a valid
    # tensor split such as "-0,1" can also resemble an option to the inner parser.
    for name in ("main_gpu", "split_mode", "tensor_split"):
        option = getattr(args, name)
        if option is not None:
            command.append("--" + name.replace("_", "-") + "=" + str(option))
    for shard in args.shards:
        command.append("--shard=" + shard)
    if mmproj is not None:
        command.extend(["--mmproj", str(mmproj)])
    if args.draft_model is not None:
        if args.draft_model.lower() == "off":
            draft_value = "off"
        else:
            draft_path = Path(args.draft_model).expanduser().absolute()
            if not draft_path.is_file():
                raise ValueError(f"draft model file does not exist: {draft_path}")
            draft_value = str(draft_path)
        command.extend(["--draft-model", draft_value])
    if args.context is not None:
        command.extend(["--context", str(args.context)])
    for name in ("settings", "machine"):
        if getattr(args, name):
            command.append(f"--{name}={getattr(args, name)}")
    for value in args.overrides:
        command.append("--set=" + value)
    if args.reprofile:
        command.append("--reprofile")
    if args.prompt_cache_mib is not None:
        command.extend(["--prompt-cache-mib", str(args.prompt_cache_mib)])
    # serve and cli run for a person, for as long as they like: without the per-layer events.
    if not args.layer_events:
        command.append("--no-layer-events")
    launch = parser.parse_args(command)
    if args.command == "serve":
        print(f"Starting API at http://{connect_host(host)}:{args.port}/v1", file=sys.stderr)
        if host == "0.0.0.0":
            print(
                f"Other devices reach it at this machine's network address, port {args.port}",
                file=sys.stderr,
            )
        if host == LOOPBACK:
            from inferssd.app.service import publish_ready

            return typed_command.run(
                launch, on_ready=lambda: publish_ready(launch.output_dir, args.port)
            )
        return typed_command.run(launch)
    if args.command in ("chat", "start"):
        from inferssd.app.service import owned

        print(f"Starting a temporary server on {LOOPBACK}:{args.port}...", file=sys.stderr)
        return run_native(
            launch,
            typed_command.inputs(launch),
            session=lambda: _use_service(args, owned(launch.output_dir, args.port), client),
            show_receipt=False,
        )
    return run_native(
        launch,
        typed_command.inputs(launch),
        session=lambda: chat(args.port, args.prompt, args.max_tokens),
    )
