#!/usr/bin/env python3
"""Verify candidate InferSSD builds locally on the same device (A/B compare + E2E functional/long-prompt checks).

Unified pre-PR local verification matching InferSSD's engineering bar:
- Phase 1 (`compare`, when `--base-build` is given): compares baseline vs. candidate back-to-back on fresh
  owned servers (`inferssd.engine.command.run_native(..., session=...)`) with one frozen `machine.json`
  profile, verified `bench/prompts/prompt-512.txt` (default), `bench/stream_chat.py` stream/top-5-logprob
  validation, `numeric` (reproducible CPU-sink bitwise check) + `default` (user defaults, optional
  `--both-orders`), `native-events.jsonl` counters, per-layer phase timing, and `strategy.json` decision diffs.
- Phase 2 (`e2e`, single owned candidate server): exercises single-slot (`-np 1`) runtime paths that a single
  512-token turn cannot cover:
  1. `stream_contract`: streaming SSE / top-5 logprob / final-count protocol on `prompt-512.txt`.
  2. `tool_and_grammar`: streaming `/v1/chat/completions` tool schema + `json_schema` with regex shorthand
     escapes (`\\d`, `\\w`, `\\s`) and `/v1/responses` (`additional_tools` + call-less `function_call_output`).
  3. `prefix_cache_multiturn`: multi-turn `cache_prompt: true` reuse (`cached_tokens > 0`) + reasoning toggle.
  4. `cancel_and_slot_hygiene`: mid-stream client disconnect after non-terminal generation + recovery + foreground
     prefix continuity (`cached_tokens` exceeding the template prefix shared with recovery).
  5. `concurrent_queue_and_cancel`: decoupled concurrent request handling (two simultaneous streaming requests plus
     a mid-stream abort while a second request is concurrently in flight/queued — passes via queuing under `-np 1`
     and exercises parallel slots under `-np > 1`).
  6. `long_prompt`: mandatory `4k` (`prompt-4096.txt`) or `36k` (`prompt-36864.txt`, crossing 8K KV grow,
     16K Metal 2 GiB, 23K Vulkan 1 GiB, and 32,768 KV/CUDA/Vulkan/Metal thresholds) with explicit context
     validation and anti-`ubatch=1` silent-fallback assertion via `ssd.prefill.graph`.
  7. Optional `mtp_multiturn` (`--mtp` / `--draft-model`) and `vision_prefix` (`--mmproj`).
"""

import argparse
import base64
import gzip
import hashlib
import http.client
import importlib.util
import json
import os
from pathlib import Path
import re
import select
import signal
import socket
import ssl
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib

ROOT = Path(__file__).resolve().parents[2]
PROMPTS = {
    "512": ("prompt-512.txt", "17ac26b4a3bc13d6c51dd10b62eb54931651d48e41ca4071c587a931a662e283"),
    "4096": ("prompt-4096.txt", "7eac0ca46f379476846f8221e2ab9617d3023c05f3655769eed523a101754dec"),
    "36864": ("prompt-36864.txt", "eecaa7f4d965dd570a2017b45df17041498967d86c9dd8e24d9e713ec926a0ef"),
}
LONG_PROMPT_ALIASES = {
    "4k": "4096",
    "4096": "4096",
    "36k": "36864",
    "36864": "36864",
}
# Authoritative minimum rendered token floors ensuring each tier crosses its intended runtime threshold
# (4K: multi-ubatch / prefill_refit; 36K: strictly > 32,768 across KV alloc, Metal, Vulkan, and CUDA).
LONG_PROMPT_MIN_TOKENS = {
    "4096": 3000,
    "36864": 32769,
}
ENGINE_LONG_PROMPT_PREFIXES = ("engine/ggml/", "engine/src/")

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
SUMMARY_LINE = re.compile(r"(?:^|\s)\[(ssd_cpu_sink_total|ssd_cpu_sink_cache|ssd_vram_tier|ssd_host_ledger)\]\s+(.*)$")
CMAKE_HOME_LINE = re.compile(r"^CMAKE_HOME_DIRECTORY:INTERNAL=(.+)$")

PROFILE_SNIPPET = r"""
import sys
sys.path.insert(0, sys.argv[1])
from inferssd.cli import main
try:
    code = main(["profile", "--reprofile", "--output", sys.argv[2]] + sys.argv[3:])
except SystemExit as stop:
    code = stop.code
sys.exit(0 if code in (0, 1) else (code if isinstance(code, int) else 2))
"""

# Run requests INSIDE run_native(..., session=...) so:
# 1. check_port=True rejects occupied ports before spawning anything;
# 2. owner.confirm_listener(port) confirms the healthy listener belongs to this owned server PID;
# 3. run_native's finally block stops the server and waits for confirmed guardian cleanup before exit.
LAUNCH_SNIPPET = r"""
import argparse, importlib.util, json, sys, time
from pathlib import Path

framework_src, verify_script, out_dir, req_cfg_path = sys.argv[1:5]
launch_argv = sys.argv[5:]
sys.path.insert(0, framework_src)

from inferssd.app.command import default_policy
from inferssd.engine.command import run_native
from inferssd.launch import typed_command

out = Path(out_dir)
policy = out / "policy.json"
policy.write_text(json.dumps(default_policy(out)), encoding="utf-8")

parser = argparse.ArgumentParser(prog="inferssd-launch")
typed_command.add_arguments(parser)
parsed = parser.parse_args(
    ["--execute", "--runtime-policy", str(policy), "--output-dir", str(out / "run"), *launch_argv]
)
launch_input = typed_command.inputs(parsed)

spec = importlib.util.spec_from_file_location("verify_local_worker", verify_script)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
cfg = json.loads(Path(req_cfg_path).read_text(encoding="utf-8"))
t0 = time.monotonic()

def run_session():
    load_s = round(time.monotonic() - t0, 1)
    kind = cfg.get("session_kind", "single")
    if kind == "e2e":
        e2e = mod._run_e2e_session(cfg)
        (out / "e2e.json").write_text(
            json.dumps({"load_s": load_s, "e2e": e2e}, indent=2) + "\n",
            encoding="utf-8",
        )
        return 0
    req = mod._send_request(
        cfg["base_url"],
        cfg["prompt_text"],
        cfg["output_tokens"],
        fields=cfg.get("fields"),
        timeout=cfg["timeout"],
    )
    (out / "request.json").write_text(
        json.dumps({"load_s": load_s, "request": req}, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0

try:
    code = run_native(parsed, launch_input, session=run_session)
except (OSError, ValueError, RuntimeError) as exc:
    print(f"inferssd: {exc}", file=sys.stderr)
    sys.exit(2)
sys.exit(int(code or 0))
"""

_STREAM_CHAT = None


def _load_stream_chat():
    global _STREAM_CHAT
    if _STREAM_CHAT is None:
        path = ROOT / "bench" / "stream_chat.py"
        spec = importlib.util.spec_from_file_location("inferssd_bench_stream_chat", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _STREAM_CHAT = mod
    return _STREAM_CHAT


def resolve_prompt(tier=None, explicit_path=None):
    if explicit_path:
        path = Path(explicit_path)
        data = path.read_bytes()
        return path, data.decode("utf-8"), hashlib.sha256(data).hexdigest()
    key = LONG_PROMPT_ALIASES.get(str(tier).lower(), str(tier)) if tier else "512"
    if key not in PROMPTS:
        raise ValueError(f"Unknown prompt tier {tier!r}; expected one of {sorted(PROMPTS)}")
    name, expected = PROMPTS[key]
    path = ROOT / "bench" / "prompts" / name
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(f"Fixed prompt SHA-256 mismatch for {path}: got {actual}, expected {expected}")
    return path, data.decode("utf-8"), actual


def _parse_nul_name_status(raw):
    """Parse `git diff --name-status -z` output, returning both old and new paths for renames/copies."""
    tokens = [tok for tok in raw.split("\0") if tok]
    paths = []
    idx = 0
    while idx < len(tokens):
        status = tokens[idx]
        idx += 1
        code = status[0] if status else ""
        if code in ("R", "C"):
            if idx + 1 < len(tokens):
                paths.append(tokens[idx])
                paths.append(tokens[idx + 1])
            idx += 2
        else:
            if idx < len(tokens):
                paths.append(tokens[idx])
            idx += 1
    return paths


def _parse_nul_porcelain(raw):
    """Parse `git status --porcelain -z` output, returning both sides of any staged/unstaged rename."""
    entries = raw.split("\0")
    paths = []
    idx = 0
    while idx < len(entries):
        entry = entries[idx]
        idx += 1
        if len(entry) <= 3:
            continue
        xy = entry[:2]
        path = entry[3:]
        if path:
            paths.append(path)
        if ("R" in xy or "C" in xy) and idx < len(entries):
            old_path = entries[idx]
            idx += 1
            if old_path:
                paths.append(old_path)
    return paths


def _git_changed_files(base_ref=None, repo_root=ROOT):
    root = Path(repo_root)
    if base_ref:
        probe = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--verify", "--quiet", f"{base_ref}^{{commit}}"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if probe.returncode != 0:
            raise ValueError(
                f"cannot resolve --base ref {base_ref!r} in {root} for --long-prompt auto; "
                "pass a valid --base <ref> or choose --long-prompt 4k|36k explicitly"
            )
        ref = base_ref
    else:
        ref = None
        for cand in ("origin/main", "main"):
            probe = subprocess.run(
                ["git", "-C", str(root), "rev-parse", "--verify", "--quiet", f"{cand}^{{commit}}"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if probe.returncode == 0:
                ref = cand
                break
        if not ref:
            raise ValueError(
                f"cannot find origin/main or main in {root} for --long-prompt auto; "
                "pass --base <ref> or choose --long-prompt 4k|36k explicitly"
            )

    diff = subprocess.run(
        ["git", "-C", str(root), "diff", "--name-status", "-z", f"{ref}...HEAD"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if diff.returncode != 0:
        err = (diff.stderr or "").strip() or f"exit {diff.returncode}"
        raise ValueError(
            f"git diff {ref}...HEAD failed in {root} ({err}) for --long-prompt auto; "
            "pass --base <ref> or choose --long-prompt 4k|36k explicitly"
        )
    files = set(_parse_nul_name_status(diff.stdout))

    status = subprocess.run(
        ["git", "-C", str(root), "status", "--porcelain", "-z"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if status.returncode != 0:
        err = (status.stderr or "").strip() or f"exit {status.returncode}"
        raise ValueError(
            f"git status failed in {root} ({err}) for --long-prompt auto; "
            "pass --base <ref> or choose --long-prompt 4k|36k explicitly"
        )
    files.update(_parse_nul_porcelain(status.stdout))
    return sorted(files), ref


def select_long_prompt_tier(spec="auto", *, base_ref=None, repo_root=ROOT, changed_files=None):
    """Select mandatory long-prompt tier (`4096` or `36864`) and human-readable reason."""
    norm = (spec or "auto").strip().lower()
    if norm in LONG_PROMPT_ALIASES:
        tier = LONG_PROMPT_ALIASES[norm]
        return tier, f"explicit --long-prompt={norm}"
    if norm != "auto":
        raise ValueError(f"Unsupported --long-prompt value {spec!r}; expected auto, 4k, or 36k")
    if changed_files is None:
        files, ref = _git_changed_files(base_ref=base_ref, repo_root=repo_root)
    else:
        files, ref = list(changed_files), base_ref or "supplied"
    engine_hits = [
        p.replace("\\", "/") for p in files
        if p.replace("\\", "/").startswith(ENGINE_LONG_PROMPT_PREFIXES)
    ]
    if engine_hits:
        return "36864", f"auto ({len(engine_hits)} engine/ggml or engine/src change(s) vs {ref}, e.g. {engine_hits[0]})"
    return "4096", f"auto (no engine/ggml or engine/src changes vs {ref})"


def numeric_context_for(prompt_tier, prompt_text, output_tokens, explicit=None):
    """Choose a shared reproducible --context size large enough for the prompt + chat template + output tokens."""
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


def e2e_context_for(long_tier, long_prompt_text, output_tokens, explicit=None):
    """Choose an E2E --context size (multiple of 8192 matching KV n_grow_default) fitting the long prompt."""
    if explicit is not None:
        val = int(explicit)
        if val <= 0:
            raise ValueError("--e2e-context must be positive")
        return val
    if str(long_tier) == "36864":
        floor = 49152
    else:
        floor = 8192
    tier_hint = int(long_tier) if str(long_tier).isdigit() else 0
    estimated = max(tier_hint, (len(long_prompt_text) + 3) // 4)
    needed = estimated + int(output_tokens) + 1024
    blocks = (needed + 8191) // 8192
    return max(floor, blocks * 8192)


def validate_context(prompt_ids, props, output_tokens, *, flag_hint="--numeric-context"):
    """Verify authoritative prompt token IDs and that server n_ctx fits prompt + output_tokens."""
    sc = _load_stream_chat()
    if not sc.token_list(prompt_ids) or not prompt_ids:
        raise ValueError("template must return nonempty authoritative token IDs")
    if not isinstance(props, dict) or not isinstance(props.get("default_generation_settings"), dict):
        raise ValueError("server /props must return default_generation_settings object")
    context = props["default_generation_settings"].get("n_ctx")
    if type(context) is not int or context < len(prompt_ids) + output_tokens:
        raise ValueError(
            f"server context ({context}) cannot hold {len(prompt_ids)} prompt + {output_tokens} output tokens; "
            f"increase {flag_hint} or test with a model whose trained context fits this tier"
        )
    return context


def check_prefill_ubatch_fallback(prefill_graphs):
    """Return ssd.prefill.graph entries where a multi-token prefill collapsed to ubatch<=1.

    Explicit refit fallbacks emit configured_max=0 (engine/src/llama-context.cpp) and may report a
    trailing batch smaller than 256 tokens; any requested_tokens > 1 with selected_ubatch <= 1 is
    flagged, while legitimate single-token requests (requested_tokens <= 1) are retained.
    """
    bad = []
    for ev in prefill_graphs or ():
        req = ev.get("requested_tokens")
        sel = ev.get("selected_ubatch")
        cfg_max = ev.get("configured_max")
        if not (isinstance(req, int) and isinstance(sel, int)):
            continue
        if req <= 1 or sel > 1:
            continue
        if cfg_max == 0 or cfg_max is None or (isinstance(cfg_max, int) and cfg_max > 1):
            bad.append(ev)
    return bad


def resolve_side_engine_dir(build_dir, framework_src, explicit_engine=None):
    """Resolve the matching engine/ source directory for one side so revisions and templates stay side-specific."""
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
    fw = Path(framework_src).resolve()
    if fw.name == "src" and fw.parent.name == "framework":
        candidate = fw.parents[1] / "engine"
        if candidate.is_dir():
            return candidate.resolve()
    return (ROOT / "engine").resolve()


def prepare_side_resources(build_dir, framework_src, out_path, *, explicit_resources=None, explicit_engine=None):
    """Return (resources_json_path, error_or_None) for one verification side."""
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
        [
            sys.executable, "-I", str(script),
            "--build", str(build_dir),
            "--engine", str(engine_dir),
            "--output", str(resources),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if res.returncode != 0:
        return None, f"engine-resources.py failed: {res.stdout[-500:]}"
    return resources, None


def extract_launch_decisions(strategy_obj):
    """Extract normalized launch decisions from strategy.json, excluding ephemeral measurement notes."""
    if not isinstance(strategy_obj, dict):
        return None
    if "chosen" in strategy_obj and isinstance(strategy_obj["chosen"], dict):
        return {
            "chosen": strategy_obj["chosen"],
            "kept": strategy_obj.get("kept", []),
            "dropped": strategy_obj.get("dropped", []),
        }
    legacy = strategy_obj.get("launch")
    if isinstance(legacy, dict):
        return legacy
    return None


def drop_caches():
    """Drop OS page cache on Linux where permitted; returns whether caches were dropped."""
    if not sys.platform.startswith("linux"):
        return False
    try:
        os.sync()
        if os.geteuid() == 0:
            with open("/proc/sys/vm/drop_caches", "w", encoding="utf-8") as f:
                f.write("3\n")
            return True
        if subprocess.run(
            ["sudo", "-n", "sysctl", "-q", "vm.drop_caches=3"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode == 0:
            return True
        return subprocess.run(
            ["sudo", "-n", "/usr/bin/tee", "/proc/sys/vm/drop_caches"],
            input=b"3\n",
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode == 0
    except OSError:
        return False


def _open_maybe_gz(path):
    p = Path(path)
    if p.exists():
        return p.open("rt", encoding="utf-8", errors="replace")
    gz = Path(str(p) + ".gz")
    if gz.exists():
        return gzip.open(gz, "rt", encoding="utf-8", errors="replace")
    return None


def parse_counters(events_path):
    """Aggregate ssd.place.layer and ssd.prefill.graph telemetry from native-events.jsonl."""
    handle = _open_maybe_gz(events_path)
    if handle is None:
        return {"missing": True}
    totals = {k: 0 for k in DETERMINISTIC + CACHE_DEPENDENT + LAYER_TIMES}
    phases = {
        "prefill": {k: 0 for k in PHASE_FIELDS},
        "decode": {k: 0 for k in PHASE_FIELDS},
    }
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
                prefill_graphs.append({
                    k: ev.get(k)
                    for k in ("requested_tokens", "configured_max", "selected_ubatch")
                    if k in ev
                })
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
    """Extract shutdown summary lines from server.log (timestamp-prefixed or bare)."""
    handle = _open_maybe_gz(log_path)
    if handle is None:
        return {"missing": True}
    out = {}
    with handle as f:
        for line in f:
            m = SUMMARY_LINE.search(line.strip())
            if not m:
                continue
            fields = dict(kv.split("=", 1) for kv in m.group(2).split() if "=" in kv)
            key = m.group(1) + ("." + fields["reason"] if "reason" in fields else "")
            out[key] = fields
    return out


def _dict_diff(a, b, prefix="", out=None, limit=40):
    if out is None:
        out = {}
    if len(out) >= limit:
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if len(out) >= limit:
                break
            path = f"{prefix}.{k}" if prefix else str(k)
            if k not in a:
                out[path] = [None, b[k]]
            elif k not in b:
                out[path] = [a[k], None]
            elif a[k] != b[k]:
                if isinstance(a[k], dict) and isinstance(b[k], dict):
                    _dict_diff(a[k], b[k], path, out, limit)
                else:
                    out[path] = [a[k], b[k]]
    elif a != b:
        out[prefix or "root"] = [a, b]
    return out


def first_difference(a, b):
    ta, tb = a.get("tokens") or [], b.get("tokens") or []
    pa, pb = a.get("probs") or [], b.get("probs") or []
    n = min(len(ta), len(tb))
    for i in range(n):
        if ta[i] != tb[i]:
            return i
        if i >= len(pa) or i >= len(pb) or pa[i] != pb[i]:
            return i
    if len(ta) != len(tb):
        return n
    if len(pa) != len(pb):
        return min(len(pa), len(pb))
    return None


def relative(a, b):
    return None if not a or b is None else round((b - a) / a * 100, 1)


def compare_runs(base, cand):
    out = {}
    for label, run in (("base", base), ("candidate", cand)):
        if run.get("error"):
            out["error"] = f"{label} side failed: {run['error']}"
            return out
        if "request" not in run:
            out["error"] = f"{label} side has no result"
            return out
    a, b = base["request"], cand["request"]
    for label, req in (("base", a), ("candidate", b)):
        tokens = req.get("tokens")
        probs = req.get("probs")
        if not isinstance(tokens, list) or not tokens:
            out["error"] = f"{label} side has empty or invalid tokens"
            return out
        if not isinstance(probs, list) or len(probs) != len(tokens):
            out["error"] = (
                f"{label} side has missing or mismatched probabilities "
                f"({len(probs) if isinstance(probs, list) else None} vs {len(tokens)})"
            )
            return out
        if not req.get("prompt_ids_sha256") or not req.get("output_sha256"):
            out["error"] = f"{label} side is missing prompt or output digests"
            return out

    out["same_prompt"] = a["prompt_ids_sha256"] == b["prompt_ids_sha256"]
    if not out["same_prompt"]:
        out["bitwise_equal"] = False
        out["error"] = "rendered prompt token IDs differ between base and candidate"
        return out

    out["bitwise_equal"] = a["output_sha256"] == b["output_sha256"]
    out["first_difference"] = None if out["bitwise_equal"] else first_difference(a, b)

    ca, cb = base.get("counters") or {"missing": True}, cand.get("counters") or {"missing": True}
    if ca.get("missing") or cb.get("missing"):
        out["routes_equal"] = False
        out["counters_missing"] = [bool(ca.get("missing")), bool(cb.get("missing"))]
        out["deterministic_work_equal"] = False
    else:
        out["routes_equal"] = bool(ca.get("routes_sha256")) and ca.get("routes_sha256") == cb.get("routes_sha256")
        out["deterministic_work_equal"] = all(
            ca.get(k) is not None and ca.get(k) == cb.get(k) for k in DETERMINISTIC
        )
    out["deterministic_work"] = {k: [ca.get(k), cb.get(k)] for k in DETERMINISTIC}
    out["cache_dependent_work"] = {
        k: [ca.get(k), cb.get(k), relative(ca.get(k), cb.get(k))] for k in CACHE_DEPENDENT
    }
    out["times"] = {
        k: [base.get(k) if k == "load_s" else a.get(k), cand.get(k) if k == "load_s" else b.get(k)]
        for k in ("load_s", "ttft_s", "total_s", "prompt_ms", "predicted_ms")
    }
    out["cold_page_cache"] = [base.get("cold_page_cache"), cand.get("cold_page_cache")]
    if any(ca.get(k) is not None or cb.get(k) is not None for k in LAYER_TIMES):
        out["layer_times"] = {k: [ca.get(k), cb.get(k), relative(ca.get(k), cb.get(k))] for k in LAYER_TIMES}
    pa, pb = ca.get("phases"), cb.get("phases")
    if isinstance(pa, dict) and isinstance(pb, dict):
        out["phases"] = {
            phase: {
                k: [
                    (pa.get(phase) or {}).get(k),
                    (pb.get(phase) or {}).get(k),
                    relative((pa.get(phase) or {}).get(k), (pb.get(phase) or {}).get(k)),
                ]
                for k in PHASE_FIELDS
            }
            for phase in ("prefill", "decode")
        }
    if ca.get("prefill_graphs") or cb.get("prefill_graphs"):
        out["prefill_graphs"] = [ca.get("prefill_graphs") or [], cb.get("prefill_graphs") or []]

    key = "launch_sha256" if base.get("launch_sha256") and cand.get("launch_sha256") else "strategy_json_sha256"
    have_launch = bool(base.get(key)) and bool(cand.get(key))
    have_ssd = bool(base.get("settings_ssd_sha256")) and bool(cand.get("settings_ssd_sha256"))
    out["launch_equal"] = (
        have_launch
        and have_ssd
        and (base.get(key), base.get("settings_ssd_sha256")) == (cand.get(key), cand.get("settings_ssd_sha256"))
    )
    if not out["launch_equal"]:
        diff = {}
        if not have_launch or not have_ssd:
            diff["missing"] = {
                "strategy": [not bool(base.get(key)), not bool(cand.get(key))],
                "settings_ssd": [not bool(base.get("settings_ssd_sha256")), not bool(cand.get("settings_ssd_sha256"))],
            }
        if "launch_strategy" in base or "launch_strategy" in cand:
            strat_diff = _dict_diff(base.get("launch_strategy") or {}, cand.get("launch_strategy") or {})
            if strat_diff:
                diff["strategy"] = strat_diff
        if base.get("settings_ssd") != cand.get("settings_ssd"):
            diff["settings_ssd"] = [base.get("settings_ssd"), cand.get("settings_ssd")]
        if diff:
            out["launch_diff"] = diff
    return out


def format_markdown_summary(comparisons=None, e2e=None):
    sections = []
    if comparisons:
        lines = [
            "#### Phase 1: Base vs. Candidate A/B Comparison",
            "",
            "| Config | Bitwise | Routes | Launch equal | Cold cache | Prompt ms (base -> cand) | Decode ms (base -> cand) | Read GB (base -> cand) |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for name, cmp in comparisons.items():
            if "error" in cmp:
                lines.append(f"| `{name}` | error | - | - | - | - | - | {cmp['error']} |")
                continue
            bw = "equal" if cmp["bitwise_equal"] else f"diff@{cmp['first_difference']}"
            rt = "missing" if cmp.get("counters_missing") else ("equal" if cmp["routes_equal"] else "diff")
            le = "yes" if cmp["launch_equal"] else "no"
            cc = f"{cmp['cold_page_cache'][0]}/{cmp['cold_page_cache'][1]}"
            pm = cmp["times"]["prompt_ms"]
            dm = cmp["times"]["predicted_ms"]
            rb = cmp["cache_dependent_work"]["read_bytes"]
            pm_s = f"{pm[0]:.1f} -> {pm[1]:.1f}" if pm[0] and pm[1] else f"{pm[0]} -> {pm[1]}"
            dm_s = f"{dm[0]:.1f} -> {dm[1]:.1f}" if dm[0] and dm[1] else f"{dm[0]} -> {dm[1]}"
            rb_s = (
                f"{rb[0]/1e9:.2f} -> {rb[1]/1e9:.2f} ({rb[2]:+.1f}%)"
                if rb[0] is not None and rb[1] is not None and rb[2] is not None
                else f"{rb[0]} -> {rb[1]}"
            )
            lines.append(f"| `{name}` | {bw} | {rt} | {le} | {cc} | {pm_s} | {dm_s} | {rb_s} |")
        sections.append("\n".join(lines))

    if e2e is not None:
        lines = [
            "#### Phase 2: Candidate E2E Functional & Long-Prompt Checks",
            "",
            "| Scenario | Status | Time (s) | Details |",
            "| --- | --- | --- | --- |",
        ]
        if e2e.get("error"):
            lines.append(f"| `session` | FAIL | {e2e.get('wall_s', '-')} | {e2e['error']} |")
        else:
            for name, info in (e2e.get("scenarios") or {}).items():
                status = (info.get("status") or "unknown").upper()
                elapsed = info.get("elapsed_s", "-")
                detail = info.get("detail") or info.get("error") or ""
                lines.append(f"| `{name}` | {status} | {elapsed} | {detail} |")
        sections.append("\n".join(lines))

    return "\n\n".join(sections)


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


def _http_post_json(base_url, path, body, timeout):
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        base_url + path,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode("utf-8", errors="replace")
            return r.status, json.loads(raw)
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"HTTP {exc.code} from {path}: {err_body}") from exc


def _parse_sse_response(resp, path, deadline):
    """Read an HTTPResponse carrying text/event-stream, rejecting SSE error events and malformed JSON."""
    chunks = []
    done = False
    event_name = ""
    for raw in resp:
        if time.monotonic() > deadline:
            raise TimeoutError(f"SSE stream on {path} exceeded timeout")
        line = raw.decode("utf-8", errors="replace").strip()
        if not line:
            event_name = ""
            continue
        if line.startswith("event:"):
            event_name = line[6:].strip().lower()
            continue
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            done = True
            break
        if not payload:
            continue
        try:
            chunk = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"malformed SSE JSON on {path}: {payload[:200]}") from exc
        if event_name == "error" or (isinstance(chunk, dict) and chunk.get("error") is not None):
            raise RuntimeError(f"SSE stream error on {path}: {chunk}")
        chunks.append(chunk)
    return chunks, done


def _http_post_sse(base_url, path, body, timeout, *, on_request_sent=None):
    data = json.dumps(body).encode("utf-8")
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(host, port, timeout=timeout)
    resp = None
    deadline = time.monotonic() + timeout
    try:
        conn.request("POST", path, body=data, headers={"Content-Type": "application/json"})
        if on_request_sent is not None:
            on_request_sent()
        resp = conn.getresponse()
        if resp.status != 200:
            err_body = resp.read(400).decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {resp.status} from {path}: {err_body}")
        return _parse_sse_response(resp, path, deadline)
    finally:
        if resp is not None:
            try:
                resp.close()
            except OSError:
                pass
        try:
            conn.close()
        except OSError:
            pass


def _apply_template_tokens(base_url, messages, timeout):
    """Return authoritative rendered prompt token IDs from /apply-template for a chat messages list."""
    sc = _load_stream_chat()
    _, resp = _http_post_json(base_url, "/apply-template", {"messages": messages}, timeout)
    tokens = resp.get("tokens") if isinstance(resp, dict) else None
    if not sc.token_list(tokens) or not tokens:
        raise RuntimeError(f"/apply-template did not return nonempty token IDs: {str(resp)[:200]}")
    return tokens


def _common_prefix_len(a, b):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def _is_nonterminal_generation_chunk(chunk):
    """Return True if an OpenAI chat SSE chunk carries non-terminal generated output."""
    if not isinstance(chunk, dict) or chunk.get("error") is not None:
        return False
    choices = chunk.get("choices")
    if not isinstance(choices, list) or not choices:
        return False
    for ch in choices:
        if not isinstance(ch, dict) or ch.get("finish_reason") is not None:
            continue
        delta = ch.get("delta")
        if not isinstance(delta, dict):
            continue
        if delta.get("content") or delta.get("reasoning_content") or delta.get("tool_calls"):
            return True
    return False


def _is_terminal_chat_chunk(chunk):
    """Return True if an OpenAI chat SSE chunk reports a non-null finish_reason."""
    if not isinstance(chunk, dict):
        return False
    choices = chunk.get("choices")
    if not isinstance(choices, list):
        return False
    return any(isinstance(ch, dict) and ch.get("finish_reason") is not None for ch in choices)


def _validate_oai_chat_stream(
    chunks,
    done,
    *,
    label,
    require_usage=True,
    require_id=False,
    expected_prompt_tokens=None,
):
    """Validate a complete OpenAI chat SSE stream: stable id, output, finish_reason, [DONE], and usage."""
    if not chunks:
        raise RuntimeError(f"{label} returned zero SSE chunks")
    if not done:
        raise RuntimeError(f"{label} ended before receiving data: [DONE]")
    stream_id = None
    finish_reason = None
    saw_output = False
    usage = None
    for chunk in chunks:
        if not isinstance(chunk, dict):
            raise RuntimeError(f"{label} emitted non-object SSE chunk: {chunk!r}")
        if chunk.get("error") is not None:
            raise RuntimeError(f"{label} emitted SSE error chunk: {chunk['error']!r}")
        cid = chunk.get("id")
        if cid is not None:
            if not isinstance(cid, str) or not cid.strip():
                raise RuntimeError(f"{label} emitted invalid completion id: {cid!r}")
            if stream_id is None:
                stream_id = cid
            elif stream_id != cid:
                raise RuntimeError(f"{label} mixed completion IDs within one stream: {stream_id!r} vs {cid!r}")
        if isinstance(chunk.get("usage"), dict):
            usage = chunk["usage"]
        choices = chunk.get("choices")
        if isinstance(choices, list):
            for ch in choices:
                if not isinstance(ch, dict):
                    continue
                delta = ch.get("delta")
                if isinstance(delta, dict) and (
                    delta.get("content") or delta.get("reasoning_content") or delta.get("tool_calls")
                ):
                    saw_output = True
                if ch.get("finish_reason") is not None:
                    finish_reason = ch["finish_reason"]
    if require_id and not stream_id:
        raise RuntimeError(f"{label} omitted completion id")
    if not saw_output:
        raise RuntimeError(f"{label} produced no content, reasoning, or tool_call deltas")
    if finish_reason is None:
        raise RuntimeError(f"{label} never emitted a finish_reason before [DONE]")
    if require_usage or expected_prompt_tokens is not None:
        if not isinstance(usage, dict):
            raise RuntimeError(f"{label} omitted final usage counts despite stream_options.include_usage=true")
        pt = usage.get("prompt_tokens")
        ct = usage.get("completion_tokens")
        tt = usage.get("total_tokens")
        if not (isinstance(pt, int) and pt > 0 and isinstance(ct, int) and ct > 0 and isinstance(tt, int) and tt == pt + ct):
            raise RuntimeError(f"{label} reported invalid usage counts: {usage!r}")
        if expected_prompt_tokens is not None and pt != expected_prompt_tokens:
            raise RuntimeError(
                f"{label} prompt_tokens mismatch: got {pt}, expected {expected_prompt_tokens}"
            )
    return {"id": stream_id, "chunks": len(chunks), "finish_reason": finish_reason, "usage": usage}


def _make_tiny_png_data_uri(width=16, height=16):
    """Build a valid 16x16 RGB PNG data URI using Python stdlib only."""
    def chunk(tag, data):
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    raw_rows = bytearray()
    for y in range(height):
        raw_rows.append(0)  # filter type None
        for x in range(width):
            raw_rows.extend(((x * 16) & 255, (y * 16) & 255, 128))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(raw_rows)))
        + chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def _extract_cached_tokens(resp):
    """Return cached prompt token count reported by /v1/chat/completions or /completion."""
    usage = resp.get("usage") if isinstance(resp, dict) else None
    if isinstance(usage, dict):
        details = usage.get("prompt_tokens_details")
        if isinstance(details, dict) and isinstance(details.get("cached_tokens"), int):
            return details["cached_tokens"]
    timings = resp.get("timings") if isinstance(resp, dict) else None
    if isinstance(timings, dict) and isinstance(timings.get("cache_n"), int):
        return timings["cache_n"]
    return 0


def _extract_chat_content(resp):
    """Return ONLY the final assistant message content string (never falling back to reasoning_content)."""
    choices = resp.get("choices") if isinstance(resp, dict) else None
    if not isinstance(choices, list) or not choices:
        return None, None
    first = choices[0] if isinstance(choices[0], dict) else {}
    msg = first.get("message") if isinstance(first.get("message"), dict) else {}
    content = msg.get("content")
    return (content if isinstance(content, str) else None), first.get("finish_reason")


def _validate_station_schema_response(resp):
    """Strictly validate the station_status json_schema response against required keys, types, and regexes."""
    content, finish_reason = _extract_chat_content(resp)
    if content is None or not content.strip():
        raise RuntimeError("json_schema structured output returned empty or null final message content")
    if finish_reason == "length":
        raise RuntimeError(f"json_schema structured output was truncated (finish_reason='length'): {content[:200]}")
    try:
        obj = json.loads(content)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"json_schema structured output is not valid JSON: {content[:200]}") from exc
    if not isinstance(obj, dict):
        raise RuntimeError(f"json_schema structured output must be a JSON object, got {type(obj).__name__}")
    required = {"station", "ok"}
    allowed = {"station", "ok", "note"}
    missing = sorted(required - set(obj))
    extra = sorted(set(obj) - allowed)
    if missing:
        raise RuntimeError(f"json_schema structured output missing required key(s): {missing}")
    if extra:
        raise RuntimeError(f"json_schema structured output has disallowed extra key(s): {extra}")
    if not isinstance(obj["station"], str) or not re.fullmatch(r"[A-Z]{2}\d{3}", obj["station"]):
        raise RuntimeError(f"json_schema 'station' failed pattern ^[A-Z]{{2}}\\d{{3}}$: {obj['station']!r}")
    if type(obj["ok"]) is not bool:
        raise RuntimeError(f"json_schema 'ok' must be boolean, got {obj['ok']!r}")
    if "note" in obj:
        if not isinstance(obj["note"], str) or not re.fullmatch(r"[a-z]+\s*[a-z]*", obj["note"]):
            raise RuntimeError(f"json_schema 'note' failed pattern ^[a-z]+\\s*[a-z]*$: {obj['note']!r}")
    return content, obj


def _extract_chat_text(resp):
    choices = resp.get("choices") if isinstance(resp, dict) else None
    if not isinstance(choices, list) or not choices:
        return ""
    msg = choices[0].get("message") or {}
    return str(msg.get("content") or msg.get("reasoning_content") or "")


def _send_request(base_url, prompt_text, n_out, fields=None, timeout=600,
                  *, min_input_tokens=None, context_flag_hint="--numeric-context"):
    sc = _load_stream_chat()
    deadline = time.monotonic() + timeout
    rem = lambda: max(1.0, deadline - time.monotonic())
    props = sc.get(base_url, "/props", rem())
    templated = sc.post(base_url, "/apply-template", sc.chat_request(prompt_text, props), rem())
    ids = templated.get("tokens")
    validate_context(ids, props, n_out, flag_hint=context_flag_hint)
    if min_input_tokens is not None and len(ids) < min_input_tokens:
        raise ValueError(
            f"rendered prompt has only {len(ids)} tokens, below required floor {min_input_tokens}"
        )
    body = {
        "prompt": ids,
        "n_predict": n_out,
        "stream": True,
        "temperature": 0,
        "top_k": 1,
        "samplers": ["top_k"],
        "seed": 0,
        "n_probs": 5,
        "post_sampling_probs": False,
        "ignore_eos": True,
        "cache_prompt": False,
        "return_tokens": True,
        "timings_per_token": True,
    }
    body.update(fields or {})
    records = []
    start_ns = time.monotonic_ns()
    with urllib.request.urlopen(sc.request(base_url + "/completion", body), timeout=rem()) as r:
        for event in sc.events(r):
            if time.monotonic() > deadline:
                raise TimeoutError(f"request exceeded {timeout}s deadline")
            records.append({"event": event, "monotonic_ns": time.monotonic_ns()})
    end_ns = time.monotonic_ns()
    summary = sc.summarize(records, start_ns, end_ns, ids, n_out)
    probs = [
        [[c["id"], c["logprob"]] for c in p["top_logprobs"]] + [[p["id"], p["logprob"]]]
        for p in summary["probabilities"]
    ]
    tokens = summary["tokens"]
    digest = hashlib.sha256(json.dumps([tokens, probs]).encode()).hexdigest()
    timings = summary["timings"]
    metrics = summary["metrics"]
    return {
        "input_tokens": len(ids),
        "prompt_ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        "tokens": tokens,
        "probs": probs,
        "output_sha256": digest,
        "ttft_s": round(metrics["ttft_s"], 3),
        "total_s": round(metrics["request_wall_s"], 3),
        "prompt_ms": timings.get("prompt_ms"),
        "predicted_ms": timings.get("predicted_ms"),
    }


def _e2e_stream_contract(cfg):
    req = _send_request(
        cfg["base_url"],
        cfg["short_prompt_text"],
        cfg["e2e_output_tokens"],
        timeout=cfg["timeout"],
        context_flag_hint="--e2e-context",
    )
    return {
        "input_tokens": req["input_tokens"],
        "output_tokens": len(req["tokens"]),
        "ttft_s": req["ttft_s"],
        "detail": f"in={req['input_tokens']} tok, out={len(req['tokens'])} tok, ttft={req['ttft_s']}s",
    }


def _e2e_tool_and_grammar(cfg):
    base_url = cfg["base_url"]
    timeout = cfg["timeout"]
    # 1. Streaming chat completion with tool schema using regex shorthand escapes (\d, \w)
    tool_body = {
        "model": "inferssd-local",
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": 0,
        "max_tokens": cfg["e2e_output_tokens"],
        "tool_choice": "auto",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "lookup_station",
                    "description": "Look up a rail telemetry station by code.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "station_code": {"type": "string", "pattern": r"^[A-Z]{2}\d{3}_\w+$"},
                            "window_s": {"type": "integer", "minimum": 1, "maximum": 3600},
                        },
                        "required": ["station_code"],
                        "additionalProperties": False,
                    },
                },
            }
        ],
        "messages": [
            {"role": "system", "content": "Use tools when asked to look up a station."},
            {"role": "user", "content": "Look up rail station AB123_north with window 60."},
        ],
    }
    tool_chunks, tool_done = _http_post_sse(base_url, "/v1/chat/completions", tool_body, timeout)
    tool_stream = _validate_oai_chat_stream(tool_chunks, tool_done, label="tool streaming", require_usage=True)

    # 2. Structured output json_schema with regex shorthand escapes (\d+, \s*)
    schema_body = {
        "model": "inferssd-local",
        "stream": False,
        "temperature": 0,
        "max_tokens": max(256, cfg["e2e_output_tokens"] * 8),
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "station_status",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "station": {"type": "string", "pattern": r"^[A-Z]{2}\d{3}$"},
                        "ok": {"type": "boolean"},
                        "note": {"type": "string", "pattern": r"^[a-z]+\s*[a-z]*$"},
                    },
                    "required": ["station", "ok"],
                    "additionalProperties": False,
                },
            },
        },
        "messages": [
            {"role": "user", "content": "Return JSON with station AB123 and ok true."},
        ],
    }
    _, schema_resp = _http_post_json(base_url, "/v1/chat/completions", schema_body, timeout)
    schema_text, schema_obj = _validate_station_schema_response(schema_resp)

    # 3. /v1/responses compatibility: additional_tools + call-less function_call_output
    resp_body = {
        "model": "inferssd-local",
        "tool_choice": "auto",
        "max_output_tokens": cfg["e2e_output_tokens"],
        "input": [
            {
                "type": "additional_tools",
                "id": "at_verify_1",
                "role": "developer",
                "tools": [
                    {
                        "type": "function",
                        "name": "query_shelf",
                        "description": "Query a telemetry shelf.",
                        "parameters": {
                            "type": "object",
                            "properties": {"shelf_id": {"type": "string", "pattern": r"^S\d+$"}},
                            "required": ["shelf_id"],
                            "additionalProperties": False,
                        },
                    }
                ],
            },
            {
                "type": "function_call_output",
                "name": "page_snapshot",
                "output": "active_station=AB123",
            },
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Acknowledge station AB123 briefly."}],
            },
        ],
    }
    _, responses_out = _http_post_json(base_url, "/v1/responses", resp_body, timeout)
    if not isinstance(responses_out, dict) or not (responses_out.get("output") or responses_out.get("id")):
        raise RuntimeError(f"/v1/responses returned unexpected payload: {str(responses_out)[:200]}")

    return {
        "tool_sse_chunks": tool_stream["chunks"],
        "tool_done": True,
        "tool_finish_reason": tool_stream["finish_reason"],
        "tool_usage": tool_stream["usage"],
        "schema_chars": len(schema_text),
        "schema_station": schema_obj["station"],
        "responses_id": responses_out.get("id"),
        "detail": (
            f"tool_sse={tool_stream['chunks']} chunks ({tool_stream['finish_reason']}), "
            f"json_schema valid ({schema_obj['station']}), /v1/responses ok"
        ),
    }


def _e2e_prefix_cache_multiturn(cfg):
    base_url = cfg["base_url"]
    timeout = cfg["timeout"]
    n_out = cfg["e2e_output_tokens"]
    sys_msg = {"role": "system", "content": "You summarize fictional rail telemetry documents concisely."}
    turn1_user = {"role": "user", "content": cfg["short_prompt_text"]}
    _, r1 = _http_post_json(
        base_url,
        "/v1/chat/completions",
        {
            "model": "inferssd-local",
            "stream": False,
            "temperature": 0,
            "seed": 0,
            "max_tokens": n_out,
            "cache_prompt": True,
            "messages": [sys_msg, turn1_user],
        },
        timeout,
    )
    a1 = _extract_chat_text(r1)
    if not a1.strip():
        raise RuntimeError("prefix-cache turn 1 returned empty assistant response")

    _, r2 = _http_post_json(
        base_url,
        "/v1/chat/completions",
        {
            "model": "inferssd-local",
            "stream": False,
            "temperature": 0,
            "seed": 0,
            "max_tokens": n_out,
            "cache_prompt": True,
            "messages": [
                sys_msg,
                turn1_user,
                {"role": "assistant", "content": a1},
                {"role": "user", "content": "Now state the single most important reliability safeguard in one sentence."},
            ],
        },
        timeout,
    )
    cached_t2 = _extract_cached_tokens(r2)
    a2 = _extract_chat_text(r2)
    if cached_t2 <= 0:
        raise RuntimeError(
            f"multi-turn prefix cache did not report any cached tokens on turn 2 (got {cached_t2})"
        )
    if not a2.strip():
        raise RuntimeError("prefix-cache turn 2 returned empty assistant response")

    # Turn 3: exercise reasoning_effort handling on the same prefix (low -> high)
    for effort in ("low", "high"):
        _, r3 = _http_post_json(
            base_url,
            "/v1/chat/completions",
            {
                "model": "inferssd-local",
                "stream": False,
                "temperature": 0,
                "seed": 0,
                "max_tokens": n_out,
                "cache_prompt": True,
                "reasoning_effort": effort,
                "messages": [sys_msg, turn1_user],
            },
            timeout,
        )
        if not _extract_chat_text(r3).strip():
            raise RuntimeError(f"reasoning_effort={effort!r} returned empty response")

    return {
        "turn2_cached_tokens": cached_t2,
        "detail": f"turn2 cached_tokens={cached_t2} (>0), reasoning_effort low/high ok",
        "_foreground_messages": [
            sys_msg,
            turn1_user,
            {"role": "assistant", "content": a1},
        ],
    }


def _bind_chunk_id(chunk, stream_id, *, require_id, label):
    """Bind completion id on the first observed chunk and reject any subsequent change or invalid id."""
    if not isinstance(chunk, dict):
        return stream_id
    cid = chunk.get("id")
    if cid is not None:
        if not isinstance(cid, str) or not cid.strip():
            raise RuntimeError(f"{label} emitted invalid completion id: {cid!r}")
        if stream_id is None:
            return cid
        if cid != stream_id:
            raise RuntimeError(f"{label} changed completion id mid-stream: {stream_id!r} -> {cid!r}")
        return stream_id
    if require_id and isinstance(chunk.get("choices"), list):
        raise RuntimeError(f"{label} omitted completion id on chat chunk")
    return stream_id


class _RawSSEReader:
    """Minimal HTTP/1.1 SSE reader over a raw socket supporting zero-wait buffered snapshot draining."""

    def __init__(self, sock, initial_bytes, *, chunked=False, content_length=None):
        self.sock = sock
        self.raw_buf = bytearray(initial_bytes)
        self.chunked = chunked
        self.content_length = content_length
        self.chunk_rem = None  # None: expecting chunk-size CRLF; >0: reading data; 0: expecting trailing CRLF
        self.body_buf = bytearray()
        self.total_decoded = 0
        self.eof = False
        self.chunked_done = False

    def is_terminated(self):
        return (
            self.chunked_done
            or self.eof
            or (self.content_length is not None and self.total_decoded >= self.content_length)
        )

    def _decode_chunked(self):
        while not self.chunked_done:
            if self.chunk_rem is None:
                nl = self.raw_buf.find(b"\r\n")
                if nl < 0:
                    return
                size_line = bytes(self.raw_buf[:nl]).split(b";", 1)[0].strip()
                del self.raw_buf[: nl + 2]
                if not size_line:
                    continue
                size = int(size_line, 16)
                if size == 0:
                    self.chunked_done = True
                    return
                self.chunk_rem = size
            if self.chunk_rem > 0:
                take = min(self.chunk_rem, len(self.raw_buf))
                if take == 0:
                    return
                self.body_buf.extend(self.raw_buf[:take])
                self.total_decoded += take
                del self.raw_buf[:take]
                self.chunk_rem -= take
            if self.chunk_rem == 0:
                if len(self.raw_buf) < 2:
                    return
                del self.raw_buf[:2]
                self.chunk_rem = None

    def _pump(self):
        if self.chunked:
            self._decode_chunked()
        elif self.raw_buf:
            if self.content_length is not None:
                rem = max(0, self.content_length - self.total_decoded)
                take = min(rem, len(self.raw_buf))
                if take:
                    self.body_buf.extend(self.raw_buf[:take])
                    self.total_decoded += take
                    del self.raw_buf[:take]
            else:
                self.body_buf.extend(self.raw_buf)
                self.total_decoded += len(self.raw_buf)
                self.raw_buf.clear()

    def readline_blocking(self, deadline):
        while True:
            self._pump()
            nl = self.body_buf.find(b"\n")
            if nl >= 0:
                line = bytes(self.body_buf[: nl + 1])
                del self.body_buf[: nl + 1]
                return line
            if self.is_terminated():
                if self.body_buf:
                    line = bytes(self.body_buf)
                    self.body_buf.clear()
                    return line
                return b""
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError("SSE read exceeded deadline")
            self.sock.settimeout(rem)
            data = self.sock.recv(65536)
            if not data:
                self.eof = True
            else:
                self.raw_buf.extend(data)

    def _socket_has_buffered_data(self):
        if hasattr(self.sock, "pending") and self.sock.pending() > 0:
            return True
        readable, _, _ = select.select([self.sock], [], [], 0.0)
        return bool(readable)

    def drain_buffered_lines(self, *, max_bytes=4 * 1024 * 1024):
        """Drain every byte already buffered in user-space or the OS socket buffer without waiting.

        Zero-timeout polling distinguishes already-sent data (even hundreds of pre-completed SSE
        events) from ongoing live generation (e.g. a fast stream emitting every few milliseconds).
        """
        drained = 0
        while not self.is_terminated():
            if not self._socket_has_buffered_data():
                break
            if drained >= max_bytes:
                raise RuntimeError(
                    f"cancel probe exceeded {max_bytes}-byte buffered snapshot limit; "
                    "cannot establish active stream state"
                )
            data = self.sock.recv(65536)
            if not data:
                self.eof = True
                break
            self.raw_buf.extend(data)
            drained += len(data)
            self._pump()
        self._pump()
        lines = []
        while True:
            nl = self.body_buf.find(b"\n")
            if nl < 0:
                break
            lines.append(bytes(self.body_buf[: nl + 1]))
            del self.body_buf[: nl + 1]
        if self.is_terminated() and self.body_buf:
            lines.append(bytes(self.body_buf))
            self.body_buf.clear()
        return lines


def _abort_active_chat_stream(
    base_url,
    messages,
    timeout,
    *,
    on_first_generation=None,
    wait_before_close=None,
    wait_timeout_s=15.0,
    require_id=False,
):
    """Open a streaming chat request, wait for a non-terminal generation event, optionally wait for
    a peer submission barrier while draining all already-buffered bytes (0.0s wait) to verify ID
    consistency and active non-terminal state, then drop the socket."""
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    body = json.dumps({
        "model": "inferssd-local",
        "stream": True,
        "temperature": 0,
        "max_tokens": 512,
        "ignore_eos": True,
        "cache_prompt": False,
        "messages": messages,
    }).encode("utf-8")

    sock = socket.create_connection((host, port), timeout=timeout)
    if parsed.scheme == "https":
        sock = ssl.create_default_context().wrap_socket(sock, server_hostname=host)
    received_bytes = 0
    nonterminal_chunks = 0
    stream_id = None
    event_name = ""
    try:
        req_head = (
            "POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            "Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n"
            "Connection: close\r\n"
            "\r\n"
        ).encode("ascii")
        sock.sendall(req_head + body)

        deadline = time.monotonic() + min(timeout, 120)
        hdr_buf = bytearray()
        while b"\r\n\r\n" not in hdr_buf:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError("cancel probe timed out waiting for HTTP headers")
            sock.settimeout(rem)
            data = sock.recv(4096)
            if not data:
                raise RuntimeError("cancel probe reached EOF before HTTP response headers")
            hdr_buf.extend(data)
            if len(hdr_buf) > 65536:
                raise RuntimeError("cancel probe HTTP response headers exceeded 64 KiB")

        sep = hdr_buf.index(b"\r\n\r\n")
        header_lines = hdr_buf[:sep].decode("iso-8859-1", errors="replace").split("\r\n")
        status_parts = header_lines[0].split(" ", 2)
        status_code = int(status_parts[1]) if len(status_parts) >= 2 and status_parts[1].isdigit() else 0
        if status_code != 200:
            preview = bytes(hdr_buf[sep + 4 : sep + 260]).decode("utf-8", errors="replace")
            raise RuntimeError(f"cancel probe returned HTTP {status_code}: {preview}")

        chunked = False
        content_length = None
        for hline in header_lines[1:]:
            if ":" not in hline:
                continue
            k, v = hline.split(":", 1)
            kl = k.strip().lower()
            vl = v.strip().lower()
            if kl == "transfer-encoding" and "chunked" in vl:
                chunked = True
            elif kl == "content-length" and vl.isdigit():
                content_length = int(vl)

        reader = _RawSSEReader(
            sock,
            hdr_buf[sep + 4 :],
            chunked=chunked,
            content_length=None if chunked else content_length,
        )

        while time.monotonic() < deadline:
            raw_line = reader.readline_blocking(deadline)
            if not raw_line:
                break
            received_bytes += len(raw_line)
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                event_name = ""
                continue
            if line.startswith("event:"):
                event_name = line[6:].strip().lower()
                continue
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            if not payload:
                continue
            try:
                chunk = json.loads(payload)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"cancel probe received malformed SSE JSON: {payload[:200]}") from exc
            if event_name == "error" or (isinstance(chunk, dict) and chunk.get("error") is not None):
                raise RuntimeError(f"cancel probe received SSE error: {chunk}")
            stream_id = _bind_chunk_id(chunk, stream_id, require_id=require_id, label="cancel probe")
            if _is_terminal_chat_chunk(chunk):
                raise RuntimeError(
                    "cancel probe emitted finish_reason before emitting a non-terminal generation event"
                )
            if _is_nonterminal_generation_chunk(chunk):
                nonterminal_chunks += 1
                if on_first_generation is not None:
                    on_first_generation()
                if wait_before_close is not None:
                    if not wait_before_close.wait(timeout=min(timeout, wait_timeout_s)):
                        raise RuntimeError(
                            "concurrent cancellation ordering failed: peer request was not submitted before abort timeout"
                        )
                    buffered_lines = reader.drain_buffered_lines()
                    for b_raw in buffered_lines:
                        received_bytes += len(b_raw)
                        b_line = b_raw.decode("utf-8", errors="replace").strip()
                        if not b_line:
                            event_name = ""
                            continue
                        if b_line.startswith("event:"):
                            event_name = b_line[6:].strip().lower()
                            continue
                        if not b_line.startswith("data:"):
                            continue
                        b_payload = b_line[5:].strip()
                        if b_payload == "[DONE]":
                            raise RuntimeError(
                                "cancel probe emitted data: [DONE] before peer submission and abort completed"
                            )
                        if not b_payload:
                            continue
                        try:
                            b_chunk = json.loads(b_payload)
                        except json.JSONDecodeError as exc:
                            raise RuntimeError(
                                f"cancel probe received malformed SSE JSON: {b_payload[:200]}"
                            ) from exc
                        if event_name == "error" or (
                            isinstance(b_chunk, dict) and b_chunk.get("error") is not None
                        ):
                            raise RuntimeError(f"cancel probe received SSE error before abort: {b_chunk}")
                        stream_id = _bind_chunk_id(
                            b_chunk, stream_id, require_id=require_id, label="cancel probe"
                        )
                        if _is_terminal_chat_chunk(b_chunk):
                            raise RuntimeError(
                                "cancel probe already emitted finish_reason before peer submission and abort completed"
                            )
                    if reader.is_terminated():
                        raise RuntimeError(
                            "cancel probe reached end of stream before peer submission and abort completed"
                        )
                break
    finally:
        # Abruptly drop socket mid-stream without draining further responses.
        try:
            sock.close()
        except OSError:
            pass

    if nonterminal_chunks <= 0 or received_bytes <= 0:
        raise RuntimeError(
            "cancel probe ended before emitting a non-terminal generation event "
            f"(bytes={received_bytes}, nonterminal_chunks={nonterminal_chunks})"
        )
    if require_id and not stream_id:
        raise RuntimeError("cancel probe omitted completion id")
    return {"bytes": received_bytes, "chunks": nonterminal_chunks, "id": stream_id}


def _e2e_cancel_and_slot_hygiene(cfg, foreground_messages=None):
    """Abort an active streaming request mid-flight and verify recovery plus foreground prefix continuity."""
    base_url = cfg["base_url"]
    timeout = cfg["timeout"]
    abort = _abort_active_chat_stream(
        base_url,
        [{"role": "user", "content": cfg["short_prompt_text"] + "\nWrite a long detailed report."}],
        timeout,
    )

    recovery_msgs = [{"role": "user", "content": "Reply with OK after cancellation recovery."}]
    # Immediately issue a follow-up request on the server.
    _, recovery = _http_post_json(
        base_url,
        "/v1/chat/completions",
        {
            "model": "inferssd-local",
            "stream": False,
            "temperature": 0,
            "max_tokens": cfg["e2e_output_tokens"],
            "cache_prompt": False,
            "messages": recovery_msgs,
        },
        timeout,
    )
    if not _extract_chat_text(recovery).strip():
        raise RuntimeError("post-cancel follow-up request returned empty content")

    # Re-check foreground conversation continuity beyond any template prefix shared with recovery.
    fg_cached = None
    fg_ok = None
    recovery_shared = None
    fg_expected_shared = None
    if foreground_messages:
        fg_followup_msgs = [
            *foreground_messages,
            {"role": "user", "content": "Confirm the name of the telemetry store."},
        ]
        recovery_tokens = _apply_template_tokens(base_url, recovery_msgs, timeout)
        fg_followup_tokens = _apply_template_tokens(base_url, fg_followup_msgs, timeout)
        fg_prev_tokens = _apply_template_tokens(base_url, foreground_messages[:-1], timeout)
        recovery_shared = _common_prefix_len(recovery_tokens, fg_followup_tokens)
        fg_expected_shared = _common_prefix_len(fg_prev_tokens, fg_followup_tokens)
        if fg_expected_shared <= recovery_shared:
            raise RuntimeError(
                "foreground continuity fixture cannot distinguish foreground prefix from recovery "
                f"(fg_expected_shared={fg_expected_shared}, recovery_shared={recovery_shared})"
            )

        _, fg = _http_post_json(
            base_url,
            "/v1/chat/completions",
            {
                "model": "inferssd-local",
                "stream": False,
                "temperature": 0,
                "max_tokens": cfg["e2e_output_tokens"],
                "cache_prompt": True,
                "messages": fg_followup_msgs,
            },
            timeout,
        )
        if not _extract_chat_text(fg).strip():
            raise RuntimeError("foreground follow-up after cancel returned empty content")
        fg_cached = _extract_cached_tokens(fg)
        if fg_cached <= recovery_shared:
            raise RuntimeError(
                "foreground follow-up after cancel did not exceed recovery shared prefix "
                f"(cached_tokens={fg_cached} <= recovery_shared={recovery_shared}, "
                f"expected foreground prefix ~{fg_expected_shared})"
            )
        fg_ok = True

    return {
        "aborted_after_bytes": abort["bytes"],
        "aborted_after_chunks": abort["chunks"],
        "foreground_continuity": fg_ok,
        "foreground_cached_tokens": fg_cached,
        "recovery_shared_tokens": recovery_shared,
        "foreground_expected_shared_tokens": fg_expected_shared,
        "detail": f"socket dropped after {abort['bytes']}B ({abort['chunks']} chunk), recovery ok"
        + (f", foreground continuity ok (cached_tokens={fg_cached} > recovery_shared={recovery_shared})" if fg_ok else ""),
    }


def _e2e_concurrent_queue_and_cancel(cfg):
    """Exercise concurrent request arrival (queuing under -np 1, parallel under -np > 1) and mid-flight cancel.

    Binds every streaming response to its exact request via stable distinct completion IDs and
    authoritative rendered prompt token counts (/apply-template == usage.prompt_tokens), and
    synchronizes cancellation on actual peer request transmission while verifying the active stream
    has not already terminated.
    """
    base_url = cfg["base_url"]
    timeout = cfg["timeout"]
    n_out = cfg["e2e_output_tokens"]

    # Sub-check A: two simultaneous streaming requests with distinct rendered prompt lengths.
    msgs_a = [{"role": "user", "content": "Reply with one concise sentence naming rail corridor ALPHA."}]
    excerpt_b = " ".join(cfg["short_prompt_text"].split()[:120])
    msgs_b = [{"role": "user", "content": excerpt_b + "\nReply with one concise sentence naming rail corridor BRAVO."}]
    expected_a = len(_apply_template_tokens(base_url, msgs_a, timeout))
    expected_b = len(_apply_template_tokens(base_url, msgs_b, timeout))
    if expected_a == expected_b:
        raise RuntimeError(
            f"concurrent isolation prompts rendered to identical length ({expected_a}); cannot distinguish swapped streams"
        )

    barrier = threading.Barrier(2)
    pair_results = {}
    pair_errors = {}

    def _run_stream(key, messages, expected_pt):
        try:
            barrier.wait(timeout=min(timeout, 30))
            body = {
                "model": "inferssd-local",
                "stream": True,
                "stream_options": {"include_usage": True},
                "temperature": 0,
                "max_tokens": n_out,
                "cache_prompt": False,
                "messages": messages,
            }
            chunks, done = _http_post_sse(base_url, "/v1/chat/completions", body, timeout)
            pair_results[key] = _validate_oai_chat_stream(
                chunks,
                done,
                label=f"concurrent stream {key}",
                require_usage=True,
                require_id=True,
                expected_prompt_tokens=expected_pt,
            )
        except Exception as exc:
            pair_errors[key] = exc

    t_a = threading.Thread(target=_run_stream, args=("A", msgs_a, expected_a))
    t_b = threading.Thread(target=_run_stream, args=("B", msgs_b, expected_b))
    t_a.start()
    t_b.start()
    t_a.join(timeout=timeout + 15)
    t_b.join(timeout=timeout + 15)
    if t_a.is_alive() or t_b.is_alive():
        raise RuntimeError("concurrent streaming pair timed out")
    if pair_errors:
        detail = "; ".join(f"{k}: {v}" for k, v in sorted(pair_errors.items()))
        raise RuntimeError(f"concurrent streaming pair failed: {detail}")
    if pair_results["A"]["id"] == pair_results["B"]["id"]:
        raise RuntimeError(
            f"concurrent streams shared identical completion id {pair_results['A']['id']!r}"
        )

    # Sub-check B: abort request 1 mid-stream ONLY after request 2's HTTP POST is sent while request 1 is active.
    abort_msgs = [{"role": "user", "content": cfg["short_prompt_text"] + "\nWrite a detailed multi-paragraph audit."}]
    peer_msgs = [{"role": "user", "content": "Acknowledge concurrent peer recovery in one sentence."}]
    expected_abort = len(_apply_template_tokens(base_url, abort_msgs, timeout))
    expected_peer = len(_apply_template_tokens(base_url, peer_msgs, timeout))
    if expected_abort == expected_peer:
        raise RuntimeError(
            f"concurrent abort/peer prompts rendered to identical length ({expected_peer}); cannot distinguish misrouted peer"
        )

    started = threading.Event()
    peer_sent = threading.Event()
    peer_result = {}
    peer_error = {}
    abort_result = {}
    abort_error = {}

    def _run_aborted():
        try:
            abort_result.update(
                _abort_active_chat_stream(
                    base_url,
                    abort_msgs,
                    timeout,
                    on_first_generation=started.set,
                    wait_before_close=peer_sent,
                    wait_timeout_s=min(timeout, float(cfg.get("cancel_order_timeout_s", 15.0))),
                    require_id=True,
                )
            )
        except Exception as exc:
            abort_error["err"] = exc
            started.set()

    def _run_peer():
        try:
            if not started.wait(timeout=min(timeout, 120)):
                raise RuntimeError("timed out waiting for active stream to enter generation")
            if abort_error:
                return
            body = {
                "model": "inferssd-local",
                "stream": True,
                "stream_options": {"include_usage": True},
                "temperature": 0,
                "max_tokens": n_out,
                "cache_prompt": False,
                "messages": peer_msgs,
            }
            chunks, done = _http_post_sse(
                base_url,
                "/v1/chat/completions",
                body,
                timeout,
                on_request_sent=peer_sent.set,
            )
            peer_result["stream"] = _validate_oai_chat_stream(
                chunks,
                done,
                label="concurrent queued peer",
                require_usage=True,
                require_id=True,
                expected_prompt_tokens=expected_peer,
            )
        except Exception as exc:
            peer_error["err"] = exc
            peer_sent.set()

    t1 = threading.Thread(target=_run_aborted)
    t2 = threading.Thread(target=_run_peer)
    t1.start()
    t2.start()
    t1.join(timeout=timeout + 15)
    t2.join(timeout=timeout + 15)
    if t1.is_alive() or t2.is_alive():
        raise RuntimeError("concurrent abort + peer check timed out")
    if abort_error:
        raise RuntimeError(f"concurrent abort probe failed: {abort_error['err']}")
    if peer_error:
        raise RuntimeError(f"concurrent peer failed after sibling abort: {peer_error['err']}")
    if "stream" not in peer_result:
        raise RuntimeError("concurrent peer did not produce a result")
    if peer_result["stream"]["id"] == abort_result["id"]:
        raise RuntimeError(
            f"concurrent peer received aborted stream completion id {abort_result['id']!r}"
        )

    return {
        "pair_ids": {k: pair_results[k]["id"] for k in ("A", "B")},
        "pair_prompt_tokens": {k: pair_results[k]["usage"]["prompt_tokens"] for k in ("A", "B")},
        "pair_chunks": {k: pair_results[k]["chunks"] for k in ("A", "B")},
        "aborted_id": abort_result["id"],
        "aborted_after_bytes": abort_result["bytes"],
        "peer_id": peer_result["stream"]["id"],
        "peer_prompt_tokens": peer_result["stream"]["usage"]["prompt_tokens"],
        "peer_finish_reason": peer_result["stream"]["finish_reason"],
        "detail": (
            f"2 simultaneous streams ok (A={expected_a} tok, B={expected_b} tok, distinct ids); "
            f"abort ({abort_result['bytes']}B, id={abort_result['id']}) + concurrent peer ok "
            f"({expected_peer} tok, id={peer_result['stream']['id']})"
        ),
    }


def _e2e_long_prompt(cfg):
    tier = cfg["long_prompt_tier"]
    min_tokens = LONG_PROMPT_MIN_TOKENS.get(tier)
    req = _send_request(
        cfg["base_url"],
        cfg["long_prompt_text"],
        cfg["e2e_output_tokens"],
        timeout=max(cfg["timeout"], 1200 if tier == "36864" else cfg["timeout"]),
        min_input_tokens=min_tokens,
        context_flag_hint="--e2e-context",
    )
    return {
        "tier": tier,
        "input_tokens": req["input_tokens"],
        "output_tokens": len(req["tokens"]),
        "ttft_s": req["ttft_s"],
        "prompt_ms": req["prompt_ms"],
        "predicted_ms": req["predicted_ms"],
        "output_sha256": req["output_sha256"],
        "detail": f"tier={tier}, in={req['input_tokens']} tok, ttft={req['ttft_s']}s, out={len(req['tokens'])} tok",
    }


def _e2e_mtp_multiturn(cfg):
    base_url = cfg["base_url"]
    timeout = cfg["timeout"]
    n_out = max(24, cfg["e2e_output_tokens"])
    turns = []
    for idx, prompt in enumerate((
        "List three components of a rail telemetry ingest pipeline.",
        "Explain briefly why checksum verification matters on storage shelves.",
    ), start=1):
        _, resp = _http_post_json(
            base_url,
            "/v1/chat/completions",
            {
                "model": "inferssd-local",
                "stream": False,
                "temperature": 0,
                "seed": 0,
                "max_tokens": n_out,
                "cache_prompt": False,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout,
        )
        text = _extract_chat_text(resp)
        if not text.strip():
            raise RuntimeError(f"MTP turn {idx} returned empty response")
        timings = resp.get("timings") if isinstance(resp.get("timings"), dict) else {}
        draft_n = timings.get("draft_n")
        draft_accepted = timings.get("draft_n_accepted")
        if not isinstance(draft_n, int) or draft_n <= 0:
            raise RuntimeError(
                f"MTP turn {idx} reported no speculative drafting (timings.draft_n={draft_n!r}); "
                "drafter is unavailable or disabled (use a model with a native MTP head or pass --draft-model)"
            )
        if not isinstance(draft_accepted, int) or draft_accepted < 0 or draft_accepted > draft_n:
            raise RuntimeError(
                f"MTP turn {idx} reported invalid timings.draft_n_accepted={draft_accepted!r} "
                f"for draft_n={draft_n}"
            )
        turns.append({
            "turn": idx,
            "predicted_n": timings.get("predicted_n"),
            "draft_n": draft_n,
            "draft_n_accepted": draft_accepted,
        })
    return {
        "turns": turns,
        "detail": (
            f"2 adaptive-draft turns ok (draft_n={[t['draft_n'] for t in turns]}, "
            f"accepted={[t['draft_n_accepted'] for t in turns]})"
        ),
    }


def _e2e_vision_prefix(cfg):
    base_url = cfg["base_url"]
    timeout = cfg["timeout"]
    n_out = cfg["e2e_output_tokens"]
    img_uri = _make_tiny_png_data_uri()
    turn1 = {
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": img_uri}},
            {"type": "text", "text": "Describe the dominant colors in this small test image in one sentence."},
        ],
    }
    _, r1 = _http_post_json(
        base_url,
        "/v1/chat/completions",
        {
            "model": "inferssd-local",
            "stream": False,
            "temperature": 0,
            "max_tokens": n_out,
            "cache_prompt": True,
            "messages": [turn1],
        },
        timeout,
    )
    a1 = _extract_chat_text(r1)
    if not a1.strip():
        raise RuntimeError("vision turn 1 returned empty response")
    _, r2 = _http_post_json(
        base_url,
        "/v1/chat/completions",
        {
            "model": "inferssd-local",
            "stream": False,
            "temperature": 0,
            "max_tokens": n_out,
            "cache_prompt": True,
            "messages": [
                turn1,
                {"role": "assistant", "content": a1},
                {"role": "user", "content": "Acknowledge with one word."},
            ],
        },
        timeout,
    )
    if not _extract_chat_text(r2).strip():
        raise RuntimeError("vision follow-up turn 2 returned empty response")
    return {"detail": "image turn + follow-up text turn ok"}


def _run_e2e_session(cfg):
    skip = set(cfg.get("skip_scenarios") or ())
    scenarios = {}
    fg_messages = None

    plan = [
        ("stream_contract", lambda: _e2e_stream_contract(cfg)),
        ("tool_and_grammar", lambda: _e2e_tool_and_grammar(cfg)),
        ("prefix_cache_multiturn", lambda: _e2e_prefix_cache_multiturn(cfg)),
        ("cancel_and_slot_hygiene", lambda: _e2e_cancel_and_slot_hygiene(cfg, fg_messages)),
        ("concurrent_queue_and_cancel", lambda: _e2e_concurrent_queue_and_cancel(cfg)),
        ("long_prompt", lambda: _e2e_long_prompt(cfg)),
    ]
    if cfg.get("run_mtp"):
        plan.append(("mtp_multiturn", lambda: _e2e_mtp_multiturn(cfg)))
    if cfg.get("run_vision"):
        plan.append(("vision_prefix", lambda: _e2e_vision_prefix(cfg)))

    for name, fn in plan:
        if name in skip:
            scenarios[name] = {"status": "skipped", "elapsed_s": 0.0, "detail": "skipped via --skip-e2e-scenario"}
            continue
        t0 = time.monotonic()
        try:
            res = fn()
            if name == "prefix_cache_multiturn" and "_foreground_messages" in res:
                fg_messages = res.pop("_foreground_messages")
            scenarios[name] = {
                "status": "pass",
                "elapsed_s": round(time.monotonic() - t0, 2),
                **res,
            }
        except Exception as exc:
            scenarios[name] = {
                "status": "fail",
                "elapsed_s": round(time.monotonic() - t0, 2),
                "error": str(exc),
            }
    return {
        "long_prompt_tier": cfg["long_prompt_tier"],
        "long_prompt_reason": cfg["long_prompt_reason"],
        "scenarios": scenarios,
    }


def _side_python(framework_src, venv_dir):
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


def _run_owned_launcher(*, side_name, build_dir, framework_src, launch_argv, req_cfg_dict,
                        out_path, timeout, drop_cache, result_filename):
    req_cfg = out_path / "request-config.json"
    req_cfg.write_text(json.dumps(req_cfg_dict) + "\n", encoding="utf-8")

    py = _side_python(framework_src, out_path.parent / f".venv-{side_name}")
    cold = drop_caches() if drop_cache else False
    launcher_log = out_path / "launcher.log"
    flags = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
    run_dir = out_path / "run"
    t0 = time.time()
    with launcher_log.open("w", encoding="utf-8") as log_file:
        proc = subprocess.Popen(
            [
                py, "-I", "-c", LAUNCH_SNIPPET,
                str(Path(framework_src).resolve()),
                str(Path(__file__).resolve()),
                str(out_path),
                str(req_cfg),
                *launch_argv,
            ],
            stdout=log_file,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            **flags,
        )
        try:
            proc.wait(timeout=max(timeout + 960, 1200))
        except subprocess.TimeoutExpired:
            if run_dir.is_dir():
                try:
                    (run_dir / "STOP").touch()
                    proc.wait(timeout=30)
                except (OSError, subprocess.TimeoutExpired):
                    pass
            if proc.poll() is None:
                _kill_tree(proc, run_dir)
            return {
                "cold_page_cache": cold,
                "wall_s": round(time.time() - t0, 1),
                "error": f"owned server run exceeded timeout ({timeout}s)",
            }

    wall_s = round(time.time() - t0, 1)
    out_file = out_path / result_filename
    if proc.returncode != 0 or not out_file.is_file():
        tail = ""
        try:
            tail = " | ".join(launcher_log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-6:])
        except OSError:
            pass
        return {
            "cold_page_cache": cold,
            "wall_s": wall_s,
            "error": tail or f"owned launcher exited {proc.returncode} without {result_filename}",
        }
    saved = json.loads(out_file.read_text(encoding="utf-8"))
    saved["cold_page_cache"] = cold
    saved["wall_s"] = wall_s
    return saved


def run_one(side_name, config, *, build_dir, framework_src, model_path, machine_path, prompt_text,
            output_tokens, port, out_dir, extra_sets, timeout, drop_cache,
            numeric_context=4096, explicit_resources=None, explicit_engine=None, draft_model=None):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    resources, res_err = prepare_side_resources(
        build_dir, framework_src, out_path,
        explicit_resources=explicit_resources,
        explicit_engine=explicit_engine,
    )
    if res_err:
        return {"config": config, "error": res_err}

    extra = ["--model", str(model_path), "--resources", str(resources), "--machine", str(machine_path),
             "--port", str(port), "--prompt-cache", "off"]
    if draft_model:
        extra += ["--draft-model", str(draft_model)]
    if config == "numeric":
        extra += ["--context", str(numeric_context), *NUMERIC_BATCH_ARGS]
        for s in NUMERIC_SETS:
            extra += ["--set", s]
    for s in extra_sets or ():
        extra += ["--set", s]

    saved = _run_owned_launcher(
        side_name=side_name,
        build_dir=build_dir,
        framework_src=framework_src,
        launch_argv=extra,
        req_cfg_dict={
            "session_kind": "single",
            "base_url": f"http://127.0.0.1:{port}",
            "prompt_text": prompt_text,
            "output_tokens": output_tokens,
            "fields": NUMERIC_DRAFTS if config == "numeric" else None,
            "timeout": timeout,
        },
        out_path=out_path,
        timeout=timeout,
        drop_cache=drop_cache,
        result_filename="request.json",
    )
    report = {
        "config": config,
        "cold_page_cache": saved.get("cold_page_cache"),
        "resources": str(resources),
        "wall_s": saved.get("wall_s"),
    }
    if saved.get("error"):
        report["error"] = saved["error"]
        return report

    run_dir = out_path / "run"
    report["load_s"] = saved.get("load_s")
    report["request"] = saved["request"]
    report["counters"] = parse_counters(run_dir / "native-events.jsonl")
    report["log_counters"] = parse_log_counters(run_dir / "server.log")
    strat_path = run_dir / "strategy.json"
    if strat_path.exists():
        raw = strat_path.read_bytes()
        report["strategy_json_sha256"] = hashlib.sha256(raw).hexdigest()
        try:
            strat = json.loads(raw.decode("utf-8"))
            decisions = extract_launch_decisions(strat)
            if isinstance(decisions, dict):
                report["launch_strategy"] = decisions
                report["launch_sha256"] = hashlib.sha256(
                    json.dumps(decisions, sort_keys=True).encode()
                ).hexdigest()
        except ValueError:
            pass
    ssd_path = run_dir / "settings.ssd"
    if ssd_path.exists():
        text = ssd_path.read_text(encoding="utf-8", errors="replace")
        report["settings_ssd"] = text
        report["settings_ssd_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return report


def run_e2e(*, build_dir, framework_src, model_path, machine_path, short_prompt_text,
            long_prompt_tier, long_prompt_text, long_prompt_reason, e2e_context,
            e2e_output_tokens, port, out_dir, extra_sets, timeout, drop_cache,
            explicit_resources=None, explicit_engine=None, skip_scenarios=(),
            run_mtp=False, draft_model=None, mmproj=None):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    resources, res_err = prepare_side_resources(
        build_dir, framework_src, out_path,
        explicit_resources=explicit_resources,
        explicit_engine=explicit_engine,
    )
    if res_err:
        return {"error": res_err}

    cache_dir = out_path / "prompt-cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    launch_argv = [
        "--model", str(model_path),
        "--resources", str(resources),
        "--machine", str(machine_path),
        "--port", str(port),
        "--context", str(e2e_context),
        "--prompt-cache", str(cache_dir),
    ]
    if draft_model:
        launch_argv += ["--draft-model", str(draft_model)]
    for s in extra_sets or ():
        launch_argv += ["--set", s]
    if mmproj:
        launch_argv += ["--", "--mmproj", str(Path(mmproj).resolve())]

    overall_timeout = max(timeout * 3, 1800 if long_prompt_tier == "36864" else 900)
    saved = _run_owned_launcher(
        side_name="candidate",
        build_dir=build_dir,
        framework_src=framework_src,
        launch_argv=launch_argv,
        req_cfg_dict={
            "session_kind": "e2e",
            "base_url": f"http://127.0.0.1:{port}",
            "short_prompt_text": short_prompt_text,
            "long_prompt_tier": long_prompt_tier,
            "long_prompt_text": long_prompt_text,
            "long_prompt_reason": long_prompt_reason,
            "e2e_output_tokens": e2e_output_tokens,
            "timeout": timeout,
            "skip_scenarios": list(skip_scenarios or ()),
            "run_mtp": bool(run_mtp or draft_model),
            "run_vision": bool(mmproj),
        },
        out_path=out_path,
        timeout=overall_timeout,
        drop_cache=drop_cache,
        result_filename="e2e.json",
    )
    if saved.get("error"):
        return {
            "error": saved["error"],
            "wall_s": saved.get("wall_s"),
            "resources": str(resources),
            "e2e_context": e2e_context,
        }

    run_dir = out_path / "run"
    e2e = saved["e2e"]
    e2e["load_s"] = saved.get("load_s")
    e2e["wall_s"] = saved.get("wall_s")
    e2e["resources"] = str(resources)
    e2e["e2e_context"] = e2e_context
    counters = parse_counters(run_dir / "native-events.jsonl")
    e2e["prefill_graphs"] = counters.get("prefill_graphs") or []
    e2e["log_counters"] = parse_log_counters(run_dir / "server.log")

    # Post-session anti-ubatch=1 silent-fallback check across multi-token prefills.
    bad_ubatch = check_prefill_ubatch_fallback(e2e["prefill_graphs"])
    if bad_ubatch and "long_prompt" in e2e.get("scenarios", {}):
        lp = e2e["scenarios"]["long_prompt"]
        if lp.get("status") == "pass":
            lp["status"] = "fail"
            lp["error"] = f"multi-token prefill silently fell back to ubatch<=1: {bad_ubatch[0]}"
            lp["ubatch_fallback"] = bad_ubatch

    return e2e


def ensure_machine_profile(machine_path, *, build_dir, framework_src, model_path, out_dir):
    mp = Path(machine_path)
    if mp.exists():
        return mp
    mp.parent.mkdir(parents=True, exist_ok=True)
    py = _side_python(framework_src, Path(out_dir) / ".venv-profile")
    print(f"[STEP] Profiling machine into {mp} ...")
    res = subprocess.run(
        [py, "-I", "-c", PROFILE_SNIPPET, str(Path(framework_src).resolve()), str(mp),
         "--build", str(build_dir), "--model", str(model_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if res.returncode != 0 or not mp.exists():
        raise SystemExit(f"inferssd profile failed (exit {res.returncode}):\n{res.stdout[-1500:]}")
    return mp


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("auto", "all", "compare", "e2e"), default="auto",
                        help="Verification mode: auto (all if --base-build given, else e2e), all, compare, or e2e")
    parser.add_argument("--base-build", help="Baseline engine build directory (required for compare/all)")
    parser.add_argument("--candidate-build", required=True, help="Candidate engine build directory")
    parser.add_argument("--model", required=True, help="Path to local GGUF model (or first shard)")
    parser.add_argument("--base-framework", default=str(ROOT / "framework" / "src"),
                        help="Baseline framework/src directory (default: current repo)")
    parser.add_argument("--candidate-framework", default=str(ROOT / "framework" / "src"),
                        help="Candidate framework/src directory (default: current repo)")
    parser.add_argument("--base-engine", help="Optional baseline engine/ source directory (inferred if omitted)")
    parser.add_argument("--candidate-engine", help="Optional candidate engine/ source directory (inferred if omitted)")
    parser.add_argument("--base-resources", help="Optional pre-built baseline engine-resources.json")
    parser.add_argument("--candidate-resources", help="Optional pre-built candidate engine-resources.json")
    parser.add_argument("--prompt-tier", choices=sorted(PROMPTS), default="512",
                        help="Fixed prompt tier for Phase 1 A/B comparison (default: 512)")
    parser.add_argument("--prompt", help="Optional custom prompt file for Phase 1 (overrides --prompt-tier)")
    parser.add_argument("--long-prompt", default="auto", choices=("auto", "4k", "36k", "4096", "36864"),
                        help="Mandatory Phase 2 long-prompt tier: auto (36k if engine/ggml or engine/src changed, else 4k), 4k, or 36k")
    parser.add_argument("--base", help="Base git ref for --long-prompt auto diff detection (default: origin/main or main)")
    parser.add_argument("--output-tokens", type=int, default=32, help="Greedy output tokens for Phase 1 (default: 32)")
    parser.add_argument("--e2e-output-tokens", type=int, default=16, help="Output tokens per Phase 2 E2E turn (default: 16)")
    parser.add_argument("--numeric-context", type=int,
                        help="Shared --context for Phase 1 numeric mode (auto-sized if omitted)")
    parser.add_argument("--e2e-context", type=int,
                        help="Shared --context for Phase 2 E2E server (auto-sized in 8192-token steps: 8192 for 4k, 57344 for default 36k)")
    parser.add_argument("--configs", default="numeric,default",
                        help="Comma-separated Phase 1 configs: numeric,default (default: numeric,default)")
    parser.add_argument("--both-orders", action="store_true",
                        help="Run Phase 1 default config in both base->candidate and candidate->base orders")
    parser.add_argument("--skip-e2e-scenario", action="append", default=[],
                        help="Skip a named Phase 2 scenario (repeatable, for targeted re-runs)")
    parser.add_argument("--mtp", action="store_true",
                        help="Enable Phase 2 multi-turn MTP/speculative decode scenario")
    parser.add_argument("--draft-model", help="Optional paired draft GGUF (also enables Phase 2 MTP scenario)")
    parser.add_argument("--mmproj", help="Optional vision mmproj GGUF (enables Phase 2 vision_prefix scenario)")
    parser.add_argument("--machine", help="Shared machine.json path (created once if absent)")
    parser.add_argument("--out", default=f"verify-local-{time.strftime('%Y%m%d-%H%M%S')}",
                        help="Output directory for logs and verification.json")
    parser.add_argument("--port", type=int, default=18180, help="Local server port (default: 18180)")
    parser.add_argument("--set", dest="extra_sets", action="append", help="Extra --set key=value override (repeatable)")
    parser.add_argument("--timeout", type=int, default=600, help="Per-phase server/request timeout in seconds")
    parser.add_argument("--no-drop-caches", action="store_true", help="Do not attempt Linux page-cache drops")
    parser.add_argument("--fail-on-numeric-diff", action="store_true",
                        help="Exit non-zero if Phase 1 numeric config outputs differ")
    args = parser.parse_args(argv)

    mode = ("all" if args.base_build else "e2e") if args.mode == "auto" else args.mode
    run_phase1 = mode in ("all", "compare")
    run_phase2 = mode in ("all", "e2e")
    if run_phase1 and not args.base_build:
        raise SystemExit(f"--base-build is required for --mode {mode}")

    short_text = long_tier = long_reason = long_text = None
    e2e_ctx = None
    if run_phase2:
        try:
            _, short_text, _ = resolve_prompt("512")
            long_tier, long_reason = select_long_prompt_tier(args.long_prompt, base_ref=args.base)
            _, long_text, _ = resolve_prompt(long_tier)
            e2e_ctx = e2e_context_for(long_tier, long_text, args.e2e_output_tokens, explicit=args.e2e_context)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc

    out_root = Path(args.out).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    profile_build = args.base_build if args.base_build else args.candidate_build
    profile_fw = args.base_framework if args.base_build else args.candidate_framework
    machine_path = ensure_machine_profile(
        args.machine or (out_root / "machine.json"),
        build_dir=profile_build,
        framework_src=profile_fw,
        model_path=args.model,
        out_dir=out_root,
    )

    runs = {}
    comparisons = {}
    prompt_path = prompt_sha = None
    numeric_ctx = None

    if run_phase1:
        prompt_path, prompt_text, prompt_sha = resolve_prompt(args.prompt_tier, args.prompt)
        numeric_ctx = numeric_context_for(
            None if args.prompt else args.prompt_tier,
            prompt_text,
            args.output_tokens,
            explicit=args.numeric_context,
        )
        configs = [c.strip() for c in args.configs.split(",") if c.strip()]
        for cfg in configs:
            if cfg not in ("numeric", "default"):
                raise SystemExit(f"Unsupported config {cfg!r}; expected numeric or default")
            print(f"[STEP] Phase 1: running {cfg} (base -> candidate) ...")
            runs[f"{cfg}-base"] = run_one(
                "base", cfg, build_dir=args.base_build, framework_src=args.base_framework,
                model_path=args.model, machine_path=machine_path, prompt_text=prompt_text,
                output_tokens=args.output_tokens, port=args.port, out_dir=out_root / f"{cfg}-base",
                extra_sets=args.extra_sets, timeout=args.timeout, drop_cache=not args.no_drop_caches,
                numeric_context=numeric_ctx, explicit_resources=args.base_resources,
                explicit_engine=args.base_engine, draft_model=args.draft_model,
            )
            runs[f"{cfg}-candidate"] = run_one(
                "candidate", cfg, build_dir=args.candidate_build, framework_src=args.candidate_framework,
                model_path=args.model, machine_path=machine_path, prompt_text=prompt_text,
                output_tokens=args.output_tokens, port=args.port, out_dir=out_root / f"{cfg}-candidate",
                extra_sets=args.extra_sets, timeout=args.timeout, drop_cache=not args.no_drop_caches,
                numeric_context=numeric_ctx, explicit_resources=args.candidate_resources,
                explicit_engine=args.candidate_engine, draft_model=args.draft_model,
            )
            comparisons[cfg] = compare_runs(runs[f"{cfg}-base"], runs[f"{cfg}-candidate"])

        if args.both_orders and "default" in configs:
            print("[STEP] Phase 1: running default reversed (candidate -> base) ...")
            runs["default-candidate-reversed"] = run_one(
                "candidate", "default", build_dir=args.candidate_build, framework_src=args.candidate_framework,
                model_path=args.model, machine_path=machine_path, prompt_text=prompt_text,
                output_tokens=args.output_tokens, port=args.port, out_dir=out_root / "default-candidate-reversed",
                extra_sets=args.extra_sets, timeout=args.timeout, drop_cache=not args.no_drop_caches,
                numeric_context=numeric_ctx, explicit_resources=args.candidate_resources,
                explicit_engine=args.candidate_engine, draft_model=args.draft_model,
            )
            runs["default-base-reversed"] = run_one(
                "base", "default", build_dir=args.base_build, framework_src=args.base_framework,
                model_path=args.model, machine_path=machine_path, prompt_text=prompt_text,
                output_tokens=args.output_tokens, port=args.port, out_dir=out_root / "default-base-reversed",
                extra_sets=args.extra_sets, timeout=args.timeout, drop_cache=not args.no_drop_caches,
                numeric_context=numeric_ctx, explicit_resources=args.base_resources,
                explicit_engine=args.base_engine, draft_model=args.draft_model,
            )
            comparisons["default-reversed"] = compare_runs(
                runs["default-base-reversed"], runs["default-candidate-reversed"]
            )

    e2e_result = None
    if run_phase2:
        print(f"[STEP] Phase 2: running candidate E2E suite (long_prompt={long_tier} [{long_reason}], n_ctx={e2e_ctx}) ...")
        e2e_result = run_e2e(
            build_dir=args.candidate_build,
            framework_src=args.candidate_framework,
            model_path=args.model,
            machine_path=machine_path,
            short_prompt_text=short_text,
            long_prompt_tier=long_tier,
            long_prompt_text=long_text,
            long_prompt_reason=long_reason,
            e2e_context=e2e_ctx,
            e2e_output_tokens=args.e2e_output_tokens,
            port=args.port,
            out_dir=out_root / "e2e-candidate",
            extra_sets=args.extra_sets,
            timeout=args.timeout,
            drop_cache=not args.no_drop_caches,
            explicit_resources=args.candidate_resources,
            explicit_engine=args.candidate_engine,
            skip_scenarios=args.skip_e2e_scenario,
            run_mtp=args.mtp,
            draft_model=args.draft_model,
            mmproj=args.mmproj,
        )

    summary_md = format_markdown_summary(comparisons=comparisons or None, e2e=e2e_result)
    payload = {
        "mode": mode,
        "machine_profile": str(machine_path),
        "prompt_path": str(prompt_path) if prompt_path else None,
        "prompt_sha256": prompt_sha,
        "output_tokens": args.output_tokens,
        "numeric_context": numeric_ctx,
        "comparisons": comparisons,
        "runs": runs,
        "e2e": e2e_result,
    }
    report_path = out_root / "verification.json"
    report_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("\n" + summary_md + "\n")
    print(f"Full report written to {report_path}")

    failed = False
    if any("error" in cmp for cmp in comparisons.values()):
        failed = True
    if args.fail_on_numeric_diff and "numeric" in comparisons:
        num = comparisons["numeric"]
        if not num.get("bitwise_equal") or not num.get("same_prompt"):
            failed = True
    if e2e_result is not None:
        if e2e_result.get("error"):
            failed = True
        for sc in (e2e_result.get("scenarios") or {}).values():
            if sc.get("status") == "fail":
                failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
