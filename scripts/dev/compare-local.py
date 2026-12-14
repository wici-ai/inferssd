#!/usr/bin/env python3
"""Compare baseline vs. candidate InferSSD builds on the same device.

Matches the automated reviewer's verification protocol:
- Freezes or reuses one machine profile (`machine.json`) so both sides derive launches from identical inputs.
- Runs fresh owned servers via `inferssd.engine.command.run_native(..., session=...)` so port ownership is
  confirmed before sending any request and owned cleanup completes before the next side starts.
- Uses verified fixed prompts (`bench/prompts/prompt-512.txt` default; `prompt-4096.txt` optional) and
  `bench/stream_chat.py` stream/top-5-logprob/final-count protocol validation.
- Supports `numeric` (reproducible CPU-sink config with shared context sized for the prompt + output tokens,
  bitwise token + top-5 logprob comparison) and `default` (user defaults, optional `--both-orders`).
- Collects `native-events.jsonl` work counters, per-layer `wall_us`/`wait_io_us`/`compute_us` split by prefill
  and decode, `ssd.prefill.graph`, normalized `strategy.json` decision diffs (`chosen`/`kept`/`dropped`,
  excluding ephemeral `notes`), `settings.ssd`, `cold_page_cache`, and `server.log` summaries.
"""

import argparse
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
PROMPTS = {
    "512": ("prompt-512.txt", "17ac26b4a3bc13d6c51dd10b62eb54931651d48e41ca4071c587a931a662e283"),
    "4096": ("prompt-4096.txt", "7eac0ca46f379476846f8221e2ab9617d3023c05f3655769eed523a101754dec"),
}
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

# Run the single completion request INSIDE run_native(..., session=...) so:
# 1. check_port=True rejects occupied ports before spawning anything;
# 2. owner.confirm_listener(port) confirms the healthy listener belongs to this owned server PID;
# 3. run_native's finally block stops the server and waits for confirmed guardian cleanup before exit.
LAUNCH_SNIPPET = r"""
import argparse, importlib.util, json, sys, time
from pathlib import Path

framework_src, compare_script, out_dir, req_cfg_path = sys.argv[1:5]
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

spec = importlib.util.spec_from_file_location("compare_local_worker", compare_script)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
cfg = json.loads(Path(req_cfg_path).read_text(encoding="utf-8"))
t0 = time.monotonic()

def run_session():
    load_s = round(time.monotonic() - t0, 1)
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
    key = tier or "512"
    if key not in PROMPTS:
        raise ValueError(f"Unknown prompt tier {key!r}; expected one of {sorted(PROMPTS)}")
    name, expected = PROMPTS[key]
    path = ROOT / "bench" / "prompts" / name
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(f"Fixed prompt SHA-256 mismatch for {path}: got {actual}, expected {expected}")
    return path, data.decode("utf-8"), actual


def numeric_context_for(prompt_tier, prompt_text, output_tokens, explicit=None):
    """Choose a shared reproducible --context size large enough for the prompt + chat template + output tokens."""
    if explicit is not None:
        val = int(explicit)
        if val <= 0:
            raise ValueError("--numeric-context must be positive")
        return val
    tier_hint = int(prompt_tier) if prompt_tier and str(prompt_tier).isdigit() else 0
    # Conservative char-to-token upper bound plus template overhead, rounded up to a 4096 multiple.
    estimated_prompt = max(tier_hint, (len(prompt_text) + 2) // 3)
    needed = estimated_prompt + int(output_tokens) + 512
    blocks = (needed + 4095) // 4096
    return max(4096, blocks * 4096)


def validate_context(prompt_ids, props, output_tokens):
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
            f"increase --numeric-context"
        )
    return context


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
                # A standalone engine build uses engine/ itself as the CMake source tree.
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
    """Return (resources_json_path, error_or_None) for one comparison side."""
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
            out["error"] = f"{label} side has missing or mismatched probabilities ({len(probs) if isinstance(probs, list) else None} vs {len(tokens)})"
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


def format_markdown_summary(comparisons):
    lines = ["| Config | Bitwise | Routes | Launch equal | Cold cache | Prompt ms (base -> cand) | Decode ms (base -> cand) | Read GB (base -> cand) |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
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
    return "\n".join(lines)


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


def _send_request(base_url, prompt_text, n_out, fields=None, timeout=600):
    sc = _load_stream_chat()
    deadline = time.monotonic() + timeout
    rem = lambda: max(1.0, deadline - time.monotonic())
    props = sc.get(base_url, "/props", rem())
    templated = sc.post(base_url, "/apply-template", sc.chat_request(prompt_text, props), rem())
    ids = templated.get("tokens")
    validate_context(ids, props, n_out)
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


def run_one(side_name, config, *, build_dir, framework_src, model_path, machine_path, prompt_text,
            output_tokens, port, out_dir, extra_sets, timeout, drop_cache,
            numeric_context=4096, explicit_resources=None, explicit_engine=None):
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
    if config == "numeric":
        extra += ["--context", str(numeric_context), *NUMERIC_BATCH_ARGS]
        for s in NUMERIC_SETS:
            extra += ["--set", s]
    for s in extra_sets or ():
        extra += ["--set", s]

    base_url = f"http://127.0.0.1:{port}"
    req_cfg = out_path / "request-config.json"
    req_cfg.write_text(
        json.dumps({
            "base_url": base_url,
            "prompt_text": prompt_text,
            "output_tokens": output_tokens,
            "fields": NUMERIC_DRAFTS if config == "numeric" else None,
            "timeout": timeout,
        }) + "\n",
        encoding="utf-8",
    )

    py = _side_python(framework_src, out_path.parent / f".venv-{side_name}")
    cold = drop_caches() if drop_cache else False
    launcher_log = out_path / "launcher.log"
    flags = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
    run_dir = out_path / "run"
    report = {"config": config, "cold_page_cache": cold, "resources": str(resources)}
    t0 = time.time()
    with launcher_log.open("w", encoding="utf-8") as log_file:
        proc = subprocess.Popen(
            [
                py, "-I", "-c", LAUNCH_SNIPPET,
                str(Path(framework_src).resolve()),
                str(Path(__file__).resolve()),
                str(out_path),
                str(req_cfg),
                *extra,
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
            report["error"] = f"owned server run exceeded timeout ({timeout}s)"
            report["wall_s"] = round(time.time() - t0, 1)
            return report

    report["wall_s"] = round(time.time() - t0, 1)
    req_out = out_path / "request.json"
    if proc.returncode != 0 or not req_out.is_file():
        tail = ""
        try:
            tail = launcher_log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-6:]
            tail = " | ".join(tail)
        except OSError:
            pass
        report["error"] = tail or f"owned launcher exited {proc.returncode} without request output"
        return report

    saved = json.loads(req_out.read_text(encoding="utf-8"))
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


def ensure_machine_profile(machine_path, *, build_dir, framework_src, model_path, out_dir):
    mp = Path(machine_path)
    if mp.exists():
        return mp
    mp.parent.mkdir(parents=True, exist_ok=True)
    py = _side_python(framework_src, Path(out_dir) / ".venv-base")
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
    parser.add_argument("--base-build", required=True, help="Baseline engine build directory")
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
                        help="Fixed prompt tier from bench/prompts/ (default: 512; 4096 is optional for long-prefill/formal checks)")
    parser.add_argument("--prompt", help="Optional custom prompt file (overrides --prompt-tier)")
    parser.add_argument("--output-tokens", type=int, default=32, help="Greedy output tokens to generate (default: 32)")
    parser.add_argument("--numeric-context", type=int,
                        help="Shared --context for numeric mode (auto-sized: 4096 for 512 prompt, 8192+ for 4K/long prompts)")
    parser.add_argument("--configs", default="numeric,default",
                        help="Comma-separated configs to run: numeric,default (default: numeric,default)")
    parser.add_argument("--both-orders", action="store_true",
                        help="Run default config in both base->candidate and candidate->base orders")
    parser.add_argument("--machine", help="Shared machine.json path (created once from --base-build if absent)")
    parser.add_argument("--out", default=f"compare-local-{time.strftime('%Y%m%d-%H%M%S')}",
                        help="Output directory for logs and comparison.json")
    parser.add_argument("--port", type=int, default=18180, help="Local server port (default: 18180)")
    parser.add_argument("--set", dest="extra_sets", action="append", help="Extra --set key=value override (repeatable)")
    parser.add_argument("--timeout", type=int, default=600, help="Per-phase server/request timeout in seconds")
    parser.add_argument("--no-drop-caches", action="store_true", help="Do not attempt Linux page-cache drops")
    parser.add_argument("--fail-on-numeric-diff", action="store_true",
                        help="Exit non-zero if numeric config outputs differ")
    args = parser.parse_args(argv)

    out_root = Path(args.out).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    prompt_path, prompt_text, prompt_sha = resolve_prompt(args.prompt_tier, args.prompt)
    numeric_ctx = numeric_context_for(
        None if args.prompt else args.prompt_tier,
        prompt_text,
        args.output_tokens,
        explicit=args.numeric_context,
    )
    machine_path = ensure_machine_profile(
        args.machine or (out_root / "machine.json"),
        build_dir=args.base_build,
        framework_src=args.base_framework,
        model_path=args.model,
        out_dir=out_root,
    )

    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    runs = {}
    comparisons = {}
    for cfg in configs:
        if cfg not in ("numeric", "default"):
            raise SystemExit(f"Unsupported config {cfg!r}; expected numeric or default")
        print(f"[STEP] Running {cfg} (base -> candidate) ...")
        runs[f"{cfg}-base"] = run_one(
            "base", cfg, build_dir=args.base_build, framework_src=args.base_framework,
            model_path=args.model, machine_path=machine_path, prompt_text=prompt_text,
            output_tokens=args.output_tokens, port=args.port, out_dir=out_root / f"{cfg}-base",
            extra_sets=args.extra_sets, timeout=args.timeout, drop_cache=not args.no_drop_caches,
            numeric_context=numeric_ctx, explicit_resources=args.base_resources, explicit_engine=args.base_engine,
        )
        runs[f"{cfg}-candidate"] = run_one(
            "candidate", cfg, build_dir=args.candidate_build, framework_src=args.candidate_framework,
            model_path=args.model, machine_path=machine_path, prompt_text=prompt_text,
            output_tokens=args.output_tokens, port=args.port, out_dir=out_root / f"{cfg}-candidate",
            extra_sets=args.extra_sets, timeout=args.timeout, drop_cache=not args.no_drop_caches,
            numeric_context=numeric_ctx, explicit_resources=args.candidate_resources, explicit_engine=args.candidate_engine,
        )
        comparisons[cfg] = compare_runs(runs[f"{cfg}-base"], runs[f"{cfg}-candidate"])

    if args.both_orders and "default" in configs:
        print("[STEP] Running default reversed (candidate -> base) ...")
        runs["default-candidate-reversed"] = run_one(
            "candidate", "default", build_dir=args.candidate_build, framework_src=args.candidate_framework,
            model_path=args.model, machine_path=machine_path, prompt_text=prompt_text,
            output_tokens=args.output_tokens, port=args.port, out_dir=out_root / "default-candidate-reversed",
            extra_sets=args.extra_sets, timeout=args.timeout, drop_cache=not args.no_drop_caches,
            numeric_context=numeric_ctx, explicit_resources=args.candidate_resources, explicit_engine=args.candidate_engine,
        )
        runs["default-base-reversed"] = run_one(
            "base", "default", build_dir=args.base_build, framework_src=args.base_framework,
            model_path=args.model, machine_path=machine_path, prompt_text=prompt_text,
            output_tokens=args.output_tokens, port=args.port, out_dir=out_root / "default-base-reversed",
            extra_sets=args.extra_sets, timeout=args.timeout, drop_cache=not args.no_drop_caches,
            numeric_context=numeric_ctx, explicit_resources=args.base_resources, explicit_engine=args.base_engine,
        )
        comparisons["default-reversed"] = compare_runs(
            runs["default-base-reversed"], runs["default-candidate-reversed"]
        )

    summary_md = format_markdown_summary(comparisons)
    payload = {
        "prompt_path": str(prompt_path),
        "prompt_sha256": prompt_sha,
        "output_tokens": args.output_tokens,
        "numeric_context": numeric_ctx,
        "machine_profile": str(machine_path),
        "comparisons": comparisons,
        "runs": runs,
    }
    report_path = out_root / "comparison.json"
    report_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("\n" + summary_md + "\n")
    print(f"Full report written to {report_path}")

    if any("error" in cmp for cmp in comparisons.values()):
        return 1
    if args.fail_on_numeric_diff and "numeric" in comparisons:
        num = comparisons["numeric"]
        if not num.get("bitwise_equal") or not num.get("same_prompt"):
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
