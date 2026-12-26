#!/usr/bin/env python3
"""Measure InferSSD on this machine: each fixed prompt on a fresh server, launched as `inferssd serve` launches it.

  python scripts/bench/run.py --model FIRST_SHARD.gguf                 # the installed InferSSD
  python scripts/bench/run.py --model FIRST_SHARD.gguf --build BUILD   # a build of this checkout

Each tier (512, then 4096) starts its own server with the default configuration, sends one greedy completion of
256 tokens with EOS ignored and no prompt cache, and stops the server. The prefill rate is prompt tokens over the
server's prompt time; the decode rate is 128 / (T256 - T128) over output tokens 129-256. Results go to OUT/<tier>/
(the server's logs and events under run/, the measurement in result.json) and OUT/summary.json, and a Markdown
table is printed. See scripts/bench/README.md.

measure() is the single run every comparison builds on: scripts/dev/verify-local.py runs it for each side.
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import chat  # noqa: E402

PROMPTS = {
    "512": ("prompt-512.txt", "17ac26b4a3bc13d6c51dd10b62eb54931651d48e41ca4071c587a931a662e283"),
    "4096": ("prompt-4096.txt", "7eac0ca46f379476846f8221e2ab9617d3023c05f3655769eed523a101754dec"),
}
OUTPUT_TOKENS = 256
WINDOW = 128  # the decode window: output tokens 129-256
PORT = 18180
STOP_GRACE = 60  # seconds an orderly stop may take: the policy's 30 s cleanup, and the server's own shutdown

# The reproducible configuration: every routed expert on the CPU sink (the elastic VRAM tier places experts by
# live timing), no read-ahead of any kind, pinned context and batch sizes, and drafts of a fixed length where the
# launch loads a draft head (the server otherwise picks the length by the time steps take).
NUMERIC_SETS = ("vram.budget=0", "prefetch.depth=0", "prefill.lookahead=0", "model.engram_prefetch=0")
NUMERIC_BATCH_ARGS = ("--batch", "512", "--ubatch", "512")
NUMERIC_DRAFTS = {"speculative.n_min": 3, "speculative.n_max": 3}

DETERMINISTIC = ("demand_bytes",)
CACHE_DEPENDENT = ("read_bytes", "read_requests", "cache_hit_bytes", "cache_hits", "cache_misses", "vram_hits")
LAYER_TIMES = ("wall_us", "wait_io_us", "compute_us")
PHASE_FIELDS = (
    "layers", "wall_us", "wait_io_us", "compute_us",
    "read_bytes", "read_requests", "vram_hits", "cache_hits", "cache_misses",
)
SUMMARY_LINE = re.compile(
    r"(?:^|\s)\[(ssd_cpu_sink_total|ssd_cpu_sink_cache|ssd_vram_tier|ssd_vk_vram|ssd_host_ledger)\]\s+(.*)$"
)
CMAKE_HOME_LINE = re.compile(r"^CMAKE_HOME_DIRECTORY:INTERNAL=(.+)$")

# The session runs INSIDE run_native(..., session=...): run_native refuses an occupied port before it starts
# anything, confirms that the healthy listener belongs to the server it owns, and stops that server and waits for
# the guardian's cleanup when the session returns.
LAUNCH_SNIPPET = r"""
import argparse, importlib.util, json, sys, time
from pathlib import Path

framework_src, session_path, session_name, out_dir, config_path, budget = sys.argv[1:7]
launch_argv = sys.argv[7:]
if framework_src:
    sys.path.insert(0, framework_src)

from inferssd.app.command import default_policy
from inferssd.engine.command import run_native
from inferssd.launch import typed_command

out = Path(out_dir)
limits = default_policy(out)
if int(budget):  # less memory than the machine has: the launch plans with it and is held to it
    if int(budget) > limits["memory_budget_bytes"]:
        sys.exit(f"inferssd bench: the memory asked for, {int(budget) / 2**30:.1f} GiB, is more than this machine's "
                 f"{limits['memory_budget_bytes'] / 2**30:.1f} GiB")
    limits["memory_budget_bytes"] = int(budget)
policy = out / "policy.json"
policy.write_text(json.dumps(limits), encoding="utf-8")

parser = argparse.ArgumentParser(prog="inferssd-launch")
typed_command.add_arguments(parser)
parsed = parser.parse_args(
    ["--execute", "--runtime-policy", str(policy), "--output-dir", str(out / "run"), *launch_argv]
)
launch_input = typed_command.inputs(parsed)

spec = importlib.util.spec_from_file_location("inferssd_bench_session", session_path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
config = json.loads(Path(config_path).read_text(encoding="utf-8"))
t0 = time.monotonic()

def session():
    saved = {"load_s": round(time.monotonic() - t0, 1)}
    try:
        saved["result"] = getattr(mod, session_name)(config)
    except Exception as exc:  # the session's failure is the measurement's result; the server still stops
        saved["error"] = f"{type(exc).__name__}: {exc}"
    (out / "session.json").write_text(json.dumps(saved, indent=2) + "\n", encoding="utf-8")
    return 0 if "result" in saved else 1

try:
    code = run_native(parsed, launch_input, session=session)
except (OSError, ValueError, RuntimeError) as exc:
    print(f"inferssd: {exc}", file=sys.stderr)
    sys.exit(2)
sys.exit(int(code or 0))
"""


def resolve_prompt(tier=None, explicit_path=None):
    """(path, text, sha256) of a fixed prompt tier, its bytes checked, or of an explicit prompt file."""
    if explicit_path:
        path = Path(explicit_path)
        data = path.read_bytes()
        return path, data.decode("utf-8"), hashlib.sha256(data).hexdigest()
    key = str(tier) if tier else "512"
    if key not in PROMPTS:
        raise ValueError(f"Unknown prompt tier {tier!r}; expected one of {sorted(PROMPTS)}")
    name, expected = PROMPTS[key]
    path = HERE / "prompts" / name
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(f"Fixed prompt SHA-256 mismatch for {path}: got {actual}, expected {expected}")
    return path, data.decode("utf-8"), actual


def numeric_context_for(prompt_tier, prompt_text, output_tokens, explicit=None):
    """A reproducible --context large enough for the prompt, the chat template and the output."""
    if explicit is not None:
        val = int(explicit)
        if val <= 0:
            raise ValueError("--numeric-context must be positive")
        return val
    tier_hint = int(prompt_tier) if prompt_tier and str(prompt_tier).isdigit() else 0
    estimated_prompt = max(tier_hint, (len(prompt_text) + 2) // 3)
    needed = estimated_prompt + int(output_tokens) + 512
    blocks = (needed + 4095) // 4096
    return max(4096, blocks * 4096)


def resolve_side_engine_dir(build_dir, framework_src, explicit_engine=None):
    """The engine/ source directory a build came from, so its revision is its own."""
    if explicit_engine:
        return Path(explicit_engine).resolve()
    cache = Path(build_dir) / "CMakeCache.txt"
    if cache.is_file():
        for line in cache.read_text(encoding="utf-8", errors="replace").splitlines():
            m = CMAKE_HOME_LINE.match(line.strip())
            if m:
                home = Path(m.group(1).strip())
                candidate = home / "engine"
                if candidate.is_dir():
                    return candidate.resolve()
                if (home / "models" / "templates").is_dir():
                    return home.resolve()
                break
    if framework_src:
        fw = Path(framework_src).resolve()
        if fw.name == "src" and fw.parent.name == "framework":
            candidate = fw.parents[1] / "engine"
            if candidate.is_dir():
                return candidate.resolve()
    return (ROOT / "engine").resolve()


def prepare_side_resources(build_dir, framework_src, out_path, *, explicit_resources=None, explicit_engine=None):
    """(engine-resources.json path, error or None): the given descriptor, else one written for the build by its
    own tree's engine-resources.py, as the installer writes it."""
    if explicit_resources:
        res_path = Path(explicit_resources).resolve()
        if not res_path.is_file():
            return None, f"resources descriptor not found: {res_path}"
        return res_path, None
    engine_dir = resolve_side_engine_dir(build_dir, framework_src, explicit_engine=explicit_engine)
    script = ROOT / "scripts" / "dev" / "engine-resources.py"
    for candidate in (
        engine_dir.parent / "scripts" / "dev" / "engine-resources.py",
        engine_dir.parent / "scripts" / "engine-resources.py",
    ):
        if candidate.is_file():
            script = candidate
            break
    resources = Path(out_path) / "engine-resources.json"
    res = subprocess.run(
        [sys.executable, "-I", str(script), "--build", str(build_dir), "--engine", str(engine_dir),
         "--output", str(resources)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if res.returncode != 0:
        return None, f"engine-resources.py failed: {res.stdout[-500:]}"
    return resources, None


def installed_python(resources):
    """The Python an installed release runs its framework with, beside its engine descriptor."""
    release = Path(resources).absolute().parent
    for relative_path in ("python/python.exe", "python/bin/python3", "venv/Scripts/python.exe", "venv/bin/python"):
        candidate = release / relative_path
        if candidate.is_file():
            return candidate
    return None


def side_python(framework_src, venv_dir):
    """A Python that imports this framework, for the launcher and the worker processes it starts with
    `python -I -m inferssd...`: a virtual environment whose site-packages names the framework's source."""
    venv = Path(venv_dir)
    py = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not py.exists():
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True)
    purelib = subprocess.check_output(
        [str(py), "-I", "-c", 'import sysconfig; print(sysconfig.get_paths()["purelib"])']
    ).decode().strip()
    Path(purelib).mkdir(parents=True, exist_ok=True)
    (Path(purelib) / "inferssd-side.pth").write_text(str(Path(framework_src).resolve()) + "\n", encoding="utf-8")
    return str(py)


def drop_caches():
    """Drop the OS page cache on Linux where permitted; whether it was dropped."""
    if not sys.platform.startswith("linux"):
        return False
    try:
        os.sync()
        if os.geteuid() == 0:
            with open("/proc/sys/vm/drop_caches", "w", encoding="utf-8") as f:
                f.write("3\n")
            return True
        if subprocess.run(["sudo", "-n", "sysctl", "-q", "vm.drop_caches=3"],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
            return True
        return subprocess.run(["sudo", "-n", "/usr/bin/tee", "/proc/sys/vm/drop_caches"], input=b"3\n",
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
    except OSError:
        return False


def _kill_tree(proc, run_dir):
    srv_pid = None
    try:
        state = json.loads((Path(run_dir) / "server-state.json").read_text(encoding="utf-8"))
        pid = state.get("pid")
        if isinstance(pid, int) and pid > 0 and state.get("returncode") is None:
            srv_pid = pid
    except (OSError, ValueError):
        pass
    for pid in [p for p in (srv_pid, proc.pid) if p and p > 0]:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            for fn in (lambda x: os.killpg(x, signal.SIGKILL), lambda x: os.kill(x, signal.SIGKILL)):
                try:
                    fn(pid)
                except (ProcessLookupError, PermissionError):
                    pass
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        pass


def _interrupt(proc):
    """Ask the launcher to stop: its stop handler, the one Ctrl+C reaches in `inferssd serve`, stops the server it
    owns and waits for the cleanup. Whether the request could be sent."""
    try:
        if os.name == "nt":
            proc.send_signal(signal.CTRL_BREAK_EVENT)  # to the launcher's own console process group
        else:
            # SIGTERM to the launcher's own session; not SIGINT, which a shell's background job starts out ignoring
            os.killpg(proc.pid, signal.SIGTERM)
        return True
    except (OSError, ValueError):
        return False


def _stop(proc, run_dir):
    """Stop the launcher and what it started: an orderly stop first, then the whole tree if that takes longer
    than STOP_GRACE seconds or is interrupted again."""
    if _interrupt(proc):
        try:
            proc.wait(timeout=STOP_GRACE)
            return
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            pass
    _kill_tree(proc, run_dir)


def _tail(path, chars=3000):
    try:
        with _open_maybe_gz(path) or open(os.devnull, encoding="utf-8") as f:
            return f.read()[-chars:]
    except OSError:
        return ""


def launch(*, python, framework_src, launch_argv, session, config, out_dir, timeout,
           memory_budget=0, env=None, drop_cache=True):
    """Run SESSION, a (module path, function name) pair, on one owned server launched with LAUNCH_ARGV.

    The function gets CONFIG and its return value is the result. Returns the result with the time the server
    took to load and whether the OS page cache was dropped first, or an error and the launcher's last words.
    Interrupted (KeyboardInterrupt), it stops the launcher and its server before it passes the interruption on."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config_path = out_dir / "session-config.json"
    config_path.write_text(json.dumps(config) + "\n", encoding="utf-8")
    cold = drop_caches() if drop_cache else False
    launcher_log = out_dir / "launcher.log"
    run_dir = out_dir / "run"
    flags = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
    # As the installed command starts its Python: isolated, and UTF-8 whatever the console code page.
    argv = [str(python), "-I", "-X", "utf8", "-c", LAUNCH_SNIPPET, str(Path(framework_src).resolve()) if framework_src else "",
            str(Path(session[0]).resolve()), session[1], str(out_dir), str(config_path), str(int(memory_budget)),
            *launch_argv]
    t0 = time.time()
    with launcher_log.open("w", encoding="utf-8") as log_file:
        proc = subprocess.Popen(argv, stdout=log_file, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                env=dict(os.environ, **(env or {})), **flags)
        end = time.monotonic() + max(timeout + 960, 1200)  # the session's own limit, and loading and stopping
        try:
            while True:
                try:
                    proc.wait(timeout=1)  # in short waits: on Windows a long one holds off Ctrl+C until it ends
                    break
                except subprocess.TimeoutExpired:
                    if time.monotonic() >= end:
                        raise
        except KeyboardInterrupt:
            _stop(proc, run_dir)
            raise
        except subprocess.TimeoutExpired:
            _stop(proc, run_dir)
            return {"cold_page_cache": cold, "wall_s": round(time.time() - t0, 1),
                    "error": f"owned server run exceeded timeout ({timeout}s)", "launcher_tail": _tail(launcher_log)}
    report = {"cold_page_cache": cold, "wall_s": round(time.time() - t0, 1)}
    try:
        saved = json.loads((out_dir / "session.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        saved = {}
    if "load_s" in saved:
        report["load_s"] = saved["load_s"]
    if proc.returncode == 0 and "result" in saved:
        report["result"] = saved["result"]
        return report
    tail = _tail(launcher_log)
    last = " | ".join(tail.strip().splitlines()[-6:])
    report["error"] = saved.get("error") or last or f"owned launcher exited {proc.returncode} without a result"
    report["launcher_tail"] = tail
    return report


def _open_maybe_gz(path):
    p = Path(path)
    if p.exists():
        return p.open("rt", encoding="utf-8", errors="replace")
    gz = Path(str(p) + ".gz")
    if gz.exists():
        return gzip.open(gz, "rt", encoding="utf-8", errors="replace")
    return None


def parse_counters(events_path):
    """Sums of the engine's per-layer events (in all and per phase), its routes' digest, and the prefill graphs."""
    handle = _open_maybe_gz(events_path)
    if handle is None:
        return {"missing": True}
    totals = {k: 0 for k in DETERMINISTIC + CACHE_DEPENDENT + LAYER_TIMES}
    phases = {"prefill": {k: 0 for k in PHASE_FIELDS}, "decode": {k: 0 for k in PHASE_FIELDS}}
    routes = []
    prefill_graphs = []
    with handle as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            kind = ev.get("ev")
            if kind == "ssd.prefill.graph":
                prefill_graphs.append({k: ev.get(k) for k in ("requested_tokens", "configured_max", "selected_ubatch")
                                       if k in ev})
                continue
            if kind != "ssd.place.layer":
                continue
            phase = phases["decode" if ev.get("decode") else "prefill"]
            phase["layers"] += 1
            for k in DETERMINISTIC + CACHE_DEPENDENT + LAYER_TIMES:
                val = ev.get(k) or 0
                totals[k] += val
                if k in phase:
                    phase[k] += val
            routes.append([ev.get("epoch"), ev.get("token"), ev.get("layer"), ev.get("selected_experts")])
    totals["routes_sha256"] = hashlib.sha256(json.dumps(routes).encode()).hexdigest()
    totals["phases"] = phases
    if prefill_graphs:
        totals["prefill_graphs"] = prefill_graphs
    return totals


def parse_log_counters(log_path):
    """The shutdown summary lines of server.log (timestamped or bare), the last of each kind and reason."""
    handle = _open_maybe_gz(log_path)
    if handle is None:
        return {"missing": True}
    out = {}
    with handle as f:
        for line in f:
            m = SUMMARY_LINE.search(line.strip())
            if not m:
                continue
            tag = m.group(1)
            tokens = m.group(2).split()
            if tag == "ssd_vk_vram":
                if not all("=" in kv and not kv.startswith("=") for kv in tokens):
                    continue
                fields = dict(kv.split("=", 1) for kv in tokens)
                if "event" in fields or not fields.get("reason"):
                    continue
            else:
                fields = dict(kv.split("=", 1) for kv in tokens if "=" in kv)
            key = tag + ("." + fields["reason"] if "reason" in fields else "")
            out[key] = fields
    return out


def extract_launch_decisions(strategy_obj):
    """The launch a strategy chose, without its notes: they quote what it measured, which differs run to run."""
    if not isinstance(strategy_obj, dict):
        return None
    if "chosen" in strategy_obj and isinstance(strategy_obj["chosen"], dict):
        return {"chosen": strategy_obj["chosen"], "kept": strategy_obj.get("kept", []),
                "dropped": strategy_obj.get("dropped", [])}
    legacy = strategy_obj.get("launch")
    if isinstance(legacy, dict):
        return legacy
    return None


def launcher_notes(log_path, limit=10):
    """What the launcher said it did before it started the server, each `inferssd launch:` line once, in order."""
    notes = []
    try:
        with open(log_path, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if line.startswith("inferssd launch:") and line[:300] not in notes:
                    notes.append(line[:300])
    except OSError:
        pass
    return notes[:limit]


def rates(request):
    """The protocol's rates of a completed request: prefill over the server's prompt time, and decode over output
    tokens 129-256 (when there are 256)."""
    out = {}
    if request.get("prompt_ms"):
        out["prefill_tokens_per_s"] = round(request["input_tokens"] / (request["prompt_ms"] / 1000.0), 3)
    stamps = request.get("token_s") or []
    if len(stamps) >= 2 * WINDOW and stamps[2 * WINDOW - 1] > stamps[WINDOW - 1]:
        out["decode_129_256_tokens_per_s"] = round(WINDOW / (stamps[2 * WINDOW - 1] - stamps[WINDOW - 1]), 3)
    return out


def measure(*, model, out_dir, prompt_text, output_tokens, config="default", python=None, framework=None,
            build=None, resources=None, engine=None, venv=None, machine=None, port=PORT, sets=(), launch_args=(),
            shards=(), context=None, context_flag="--context", timeout=600, memory_budget=0, env=None,
            drop_cache=True, layer_events=True):
    """One fresh owned server, one greedy completion of PROMPT_TEXT, and the run's evidence.

    CONFIG is `default` (what a user gets) or `numeric` (the reproducible configuration). The engine is RESOURCES,
    or a descriptor written for BUILD; the framework is FRAMEWORK's source (in a virtual environment at VENV) or,
    without it, the one PYTHON imports. MACHINE is a frozen machine profile; without it the launcher uses the one
    it measured. MEMORY_BUDGET, when set, is less memory than the machine has, to plan and hold the launch to.
    Without LAYER_EVENTS the engine writes no per-layer events, as `inferssd serve` runs it, and the report has
    no per-layer counters."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    resources, res_err = prepare_side_resources(build, framework, out_path, explicit_resources=resources,
                                                explicit_engine=engine)
    if res_err:
        return {"config": config, "error": res_err}
    if framework:
        python = side_python(framework, venv or out_path.parent / ".venv")
    python = python or sys.executable

    argv = ["--model", str(model), "--resources", str(resources), "--port", str(port), "--prompt-cache", "off"]
    for shard in shards or ():
        argv += ["--shard", str(shard)]
    if machine:
        argv += ["--machine", str(machine)]
    if config == "numeric":
        argv += ["--context", str(context or 4096), *NUMERIC_BATCH_ARGS]
        for s in NUMERIC_SETS:
            argv += ["--set", s]
    elif context:
        argv += ["--context", str(context)]
    for s in sets or ():
        argv += ["--set", s]
    if not layer_events:
        argv.append("--no-layer-events")
    argv += list(launch_args or ())

    t0 = time.time()
    saved = launch(
        python=python, framework_src=framework, launch_argv=argv,
        session=(Path(__file__).resolve(), "session"),
        config={"base_url": f"http://127.0.0.1:{port}", "prompt_text": prompt_text, "output_tokens": output_tokens,
                "fields": NUMERIC_DRAFTS if config == "numeric" else None, "timeout": timeout,
                "context_flag": context_flag},
        out_dir=out_path, timeout=timeout, memory_budget=memory_budget, env=env, drop_cache=drop_cache,
    )
    report = {"config": config, "resources": str(resources), "cold_page_cache": saved.get("cold_page_cache"),
              "wall_s": saved.get("wall_s")}
    if memory_budget:
        report["memory_budget_bytes"] = int(memory_budget)
    for key in ("load_s", "error", "launcher_tail"):
        if key in saved:
            report[key] = saved[key]
    if "result" in saved:
        report["request"] = saved["result"]
        report.update(rates(saved["result"]))

    run_dir = out_path / "run"
    launched = run_dir / "guardian-launch.json"  # written when the launcher starts the server
    if launched.exists():
        report["prepare_s"] = round(max(0.0, launched.stat().st_mtime - t0), 1)
    report["launcher_notes"] = launcher_notes(out_path / "launcher.log")
    if layer_events:
        report["counters"] = parse_counters(run_dir / "native-events.jsonl")
    report["log_counters"] = parse_log_counters(run_dir / "server.log")
    strat_path = run_dir / "strategy.json"
    if strat_path.exists():
        raw = strat_path.read_bytes()
        report["strategy_json_sha256"] = hashlib.sha256(raw).hexdigest()
        try:
            decisions = extract_launch_decisions(json.loads(raw.decode("utf-8")))
        except ValueError:
            decisions = None
        if isinstance(decisions, dict):
            report["launch_strategy"] = decisions
            report["launch_sha256"] = hashlib.sha256(json.dumps(decisions, sort_keys=True).encode()).hexdigest()
    ssd_path = run_dir / "settings.ssd"
    if ssd_path.exists():
        text = ssd_path.read_text(encoding="utf-8", errors="replace")
        report["settings_ssd"] = text
        report["settings_ssd_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if "error" in report:
        report["server_tail"] = _tail(run_dir / "server.log")
    return report


def session(config):
    """measure()'s session, inside the launcher: the one completion."""
    return chat.complete(config["base_url"], config["prompt_text"], config["output_tokens"],
                         fields=config.get("fields"), timeout=config["timeout"],
                         context_flag_hint=config.get("context_flag", "--context"))


def _resource_identity(path):
    try:
        desc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}
    caps = desc.get("capabilities") if isinstance(desc.get("capabilities"), dict) else {}
    return {"version": desc.get("tag") or desc.get("version"), "revision": desc.get("revision"),
            "platform": caps.get("platform"), "gpu_backends": caps.get("gpu_backends")}


def markdown(summary):
    engine = summary.get("engine") or {}
    lines = [
        f"InferSSD {engine.get('version') or 'unknown'} ({(engine.get('revision') or 'unknown')[:12]}), "
        f"{engine.get('platform') or 'unknown'}, GPU backends: {', '.join(engine.get('gpu_backends') or []) or 'none'}",
        f"Model: {summary['model']} · {summary['config']} configuration · {summary['output_tokens']} output tokens"
        + (f" · memory budget {summary['memory_budget_bytes'] / 2**30:.1f} GiB" if summary.get("memory_budget_bytes")
           else ""),
        "",
        "| Tier | Input tokens | Prefill (tok/s) | Decode 129-256 (tok/s) | TTFT (s) | Total (s) | Load (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary["tiers"]:
        if row.get("error"):
            lines.append(f"| {row['tier']} | failed: {row['error'][:200]} | | | | | |")
            continue

        def cell(key):
            value = row.get(key)
            return "" if value is None else (f"{value:.3f}" if isinstance(value, float) else str(value))

        lines.append(f"| {row['tier']} | {cell('input_tokens')} | {cell('prefill_tokens_per_s')} | "
                     f"{cell('decode_129_256_tokens_per_s')} | {cell('ttft_s')} | {cell('total_s')} | {cell('load_s')} |")
    if summary.get("interrupted"):
        lines += ["", "Interrupted: the tiers missing above did not run."]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="the GGUF file (its first shard)")
    parser.add_argument("--ple", "--shard", dest="shards", action="append", default=[], metavar="FNAME,...",
                        help="extra GGUF shards of the model, comma separated, repeatable (for example a separate "
                             "per-layer embedding table)")
    parser.add_argument("--build", help="a build directory of this checkout (default: the installed InferSSD)")
    parser.add_argument("--resources", help="an engine descriptor, engine-resources.json (default: the installed "
                        "InferSSD's, or one written for --build)")
    parser.add_argument("--framework", help="the framework source with --build (default: this checkout's)")
    parser.add_argument("--machine", help="a machine profile to launch with as it is (default: the one the "
                        "launcher measured)")
    parser.add_argument("--tier", action="append", choices=sorted(PROMPTS, key=int),
                        help="a prompt tier, repeatable (default: 512 then 4096)")
    parser.add_argument("--prompt", help="a prompt file instead of the fixed tiers")
    parser.add_argument("--output-tokens", type=int, default=OUTPUT_TOKENS)
    parser.add_argument("--config", choices=("default", "numeric"), default="default",
                        help="default: what a user gets; numeric: the reproducible configuration")
    parser.add_argument("--context", type=int, help="the server's context in tokens (default: the launcher's "
                        "choice for the model and machine)")
    parser.add_argument("--set", dest="sets", action="append", default=[], help="a typed key=value setting")
    parser.add_argument("--memory-gib", type=float, help="plan with this much memory, less than the machine has")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--timeout", type=int, default=3600, help="seconds a request may take (default: 3600)")
    parser.add_argument("--layer-events", action="store_true", help="record the engine's per-layer events and "
                        "counters (off by default, as `inferssd serve` runs)")
    parser.add_argument("--no-drop-caches", action="store_true", help="leave the Linux page cache as it is")
    parser.add_argument("--out", default=f"bench-{time.strftime('%Y%m%d-%H%M%S')}", help="a new output directory")
    args = parser.parse_args(argv)

    out_root = Path(args.out).resolve()
    if out_root.exists() and any(out_root.iterdir()):
        parser.error(f"{out_root} is not empty")
    framework = args.framework
    python = None
    resources = args.resources
    if args.build:
        framework = framework or str(ROOT / "framework" / "src")
    else:
        if not resources:
            sys.path.insert(0, str(ROOT / "framework" / "src"))
            from inferssd.launch.resources import installed_resources
            resources = str(installed_resources())
        if not Path(resources).is_file():
            parser.error(f"no engine descriptor at {resources}: install InferSSD, or pass --build")
        if not framework:
            python = installed_python(resources)
            if python is None:
                parser.error(f"no installed InferSSD beside {resources}: pass --framework or --build")
    if args.tier and len(set(args.tier)) != len(args.tier):
        parser.error("give each --tier once: a tier's results go to its own directory")
    if args.prompt:
        tiers = [("custom", resolve_prompt(explicit_path=args.prompt))]
    else:
        tiers = [(t, resolve_prompt(t)) for t in (args.tier or sorted(PROMPTS, key=int))]
    memory_budget = int(args.memory_gib * 2 ** 30) if args.memory_gib else 0

    summary = {"model": Path(args.model).name, "config": args.config, "output_tokens": args.output_tokens,
               "memory_budget_bytes": memory_budget or None, "tiers": []}
    for name in ("SIGTERM", "SIGHUP", "SIGBREAK"):  # a stop request ends the run as Ctrl+C does
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), _interrupted)
    try:
        _run_tiers(args, tiers, summary, out_root, python, framework, resources, memory_budget)
    except KeyboardInterrupt:
        summary["interrupted"] = True
        print("\nInterrupted: the server was stopped, and no further tier runs.", file=sys.stderr)
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n" + markdown(summary) + "\n")
    print(f"Results written to {out_root}")
    if summary.get("interrupted"):
        return 130
    return 1 if any(row.get("error") for row in summary["tiers"]) else 0


def _interrupted(number, _frame):
    raise KeyboardInterrupt(f"signal {number}")


def _run_tiers(args, tiers, summary, out_root, python, framework, resources, memory_budget):
    for tier, (prompt_path, prompt_text, prompt_sha) in tiers:
        print(f"[STEP] {tier}: a fresh server and one request ...", flush=True)
        context = args.context or (numeric_context_for(None if tier == "custom" else tier, prompt_text,
                                                       args.output_tokens) if args.config == "numeric" else None)
        report = measure(model=Path(args.model).resolve(), out_dir=out_root / tier, prompt_text=prompt_text,
                         output_tokens=args.output_tokens, config=args.config, python=python, framework=framework,
                         build=args.build, resources=resources, venv=out_root / ".venv", machine=args.machine,
                         port=args.port, sets=args.sets, shards=args.shards, context=context, timeout=args.timeout,
                         memory_budget=memory_budget, drop_cache=not args.no_drop_caches,
                         layer_events=args.layer_events)
        report.update(tier=tier, prompt=str(prompt_path), prompt_sha256=prompt_sha)
        (out_root / tier / "result.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        summary.setdefault("engine", _resource_identity(report.get("resources")))
        request = report.get("request") or {}
        row = {"tier": tier, "input_tokens": request.get("input_tokens"), "ttft_s": request.get("ttft_s"),
               "total_s": request.get("total_s"), "load_s": report.get("load_s"),
               "cold_page_cache": report.get("cold_page_cache"),
               **{k: report[k] for k in ("prefill_tokens_per_s", "decode_129_256_tokens_per_s") if k in report}}
        if report.get("error"):
            row["error"] = report["error"]
        summary["tiers"].append(row)


if __name__ == "__main__":
    sys.exit(main())
