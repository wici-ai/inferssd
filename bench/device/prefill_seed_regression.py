#!/usr/bin/env python3
"""Run the prefill seed regression on an exclusively reserved CUDA or ROCm device."""

import argparse
import json
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

from prefill_seed_gate import evaluate

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import stream_chat


def cases():
    for rows in (16, 32):
        for tag in ("off-first", "on-first", "on-reverse", "off-reverse"):
            yield rows, tag, tag.startswith("on-")
    yield 8, "off-first", False
    yield 8, "on-first", True
    for rows in (16, 32):
        yield rows, "fixed-off", False
        yield rows, "fixed-on", True


def wait_ready(server, url, timeout):
    end = time.monotonic() + timeout
    while time.monotonic() < end and server.poll() is None:
        try:
            if stream_chat.get(url, "/health", 2).get("status") == "ok":
                return
        except (OSError, urllib.error.URLError):
            pass
        time.sleep(0.25)
    raise RuntimeError(f"server failed to become ready, exit status {server.poll()}")


def completion(url, prompt, target, timeout):
    body = {"prompt": prompt, "n_predict": 16, "cache_prompt": False, "temperature": 0,
            "seed": 7, "return_tokens": True, "ignore_eos": True, "stream": True}
    if target is not None:
        body["grammar"] = "root ::= " + " ".join(f"<[{token}]>" for token in target)
    tokens = []
    first = None
    final = None
    start = time.perf_counter()
    with stream_chat.deadline(timeout), urllib.request.urlopen(stream_chat.request(url + "/completion", body), timeout=timeout) as response:
        for event in stream_chat.events(response):
            if event.get("stop"):
                final = event["timings"]
                break
            ids = event.get("tokens", [])
            if ids and first is None:
                first = time.perf_counter()
            tokens.extend(ids)
    end = time.perf_counter()
    if (first is None or not final or (final["prompt_n"], final["predicted_n"], final["cache_n"]) != (len(prompt), 16, 0)
            or len(tokens) != 16 or (target is not None and tokens != target)):
        raise RuntimeError("request did not satisfy the prompt, output or KV-cache contract")
    return {"tokens": tokens, "ttft": first - start, "wall": end - start, "postfirst": end - first}


def phases(trace):
    phases = {name: {"read_bytes": 0} for name in ("prefill", "decode")}
    seen = set()
    for line in trace:
        event = json.loads(line)
        if event["ev"] == "ssd.place.layer":
            name = "decode" if event["decode"] else "prefill"
            seen.add(name)
            phases[name]["read_bytes"] += event["read_bytes"]
    if seen != phases.keys():
        raise RuntimeError("request lacks prefill or decode I/O telemetry")
    return phases


def early_allocations(log):
    _, present, prompt_log = log.partition("new prompt,")
    prefill_end = re.search(r"\[ssd_vram_prefill_scratch\] status=released [^\r\n]+ phase=decode", prompt_log)
    if not present or prefill_end is None:
        raise RuntimeError("server log lacks the first prefill-to-decode boundary")
    return [list(map(int, row)) for row in re.findall(
        r"reason=allocated .*?capacity_bytes=(\d+) slots=(\d+)", prompt_log[:prefill_end.start()])]


def run_arm(args, arm, settings, prompt, enabled, targets):
    arm.mkdir()
    config, telemetry, log = (arm / name for name in ("settings.ssd", "telemetry.jsonl", "server.log"))
    config.write_text(settings + f"\nprefill.seed_budget = {args.seed_budget if enabled else 0}\n", encoding="utf-8")
    with socket.socket() as available:
        available.bind(("127.0.0.1", 0))
        port = available.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    command = [args.server, "-m", args.model, "--host", "127.0.0.1", "--port", str(port), "-c", str(args.context),
               "-np", "1", "--fit", "off", "--cache-ram", "0", "--spec-type", "none", "--no-warmup",
               "-t", str(args.threads), "-tb", str(args.threads), "--device", args.device, "-ngl", "all",
               "--ssd-settings", config, "--ssd-telemetry", telemetry, "--defer-experts"]
    requests = []
    with log.open("wb") as output:
        server = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT)
        try:
            wait_ready(server, url, args.timeout)
            with telemetry.open("rb") as events:
                events.seek(0, 2)
                for target in targets or [None] * 3:
                    result = completion(url, prompt, target, args.timeout)
                    result["phases"] = phases(events)
                    requests.append(result)
        finally:
            server.terminate()
            try:
                server.wait(10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
    text = log.read_text(encoding="utf-8", errors="replace")
    contexts = set(re.findall(r"n_ctx_seq\s*=\s*(\d+)", text))
    if contexts != {str(args.context)}:
        raise RuntimeError(f"server reported unexpected context {contexts}")
    accounting = re.findall(r"\[ssd_prefill_seed_trial\] rows=(\d+) slots=(\d+) bytes=(\d+) charged=(\d+) limit=(\d+) amortized=(\d+)", text)
    reuse = re.findall(r"event=reuse prompt=(\d+) retained=(\d+) reused=(\d+) limit=(\d+)", text)
    slots = re.findall(r"event=decode_grow[^\r\n]*?\bafter_slots=(\d+)", text)
    return {"requests": requests, "context": args.context, "prompt": prompt, "fixed_targets": targets,
            "page_accounting": [list(map(int, row)) for row in accounting],
            "reuse": [list(map(int, row)) for row in reuse], "decode_slots": list(map(int, slots)),
            "early_allocations": early_allocations(text)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("server", "model", "settings", "prompts", "output"):
        parser.add_argument("--" + name, required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--device", required=True)
    parser.add_argument("--context", required=True, type=int)
    parser.add_argument("--seed-budget", required=True, type=int)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=360)
    args = parser.parse_args()
    if min(args.context, args.seed_budget, args.threads, args.timeout) <= 0:
        parser.error("context, seed budget, threads and timeout must be positive")
    prompts = json.loads(args.prompts.read_bytes())
    if any(not stream_chat.token_list(prompts.get(str(n))) or len(prompts[str(n)]) != n for n in (8, 16, 32)):
        parser.error("prompts must give token ID arrays of 8, 16 and 32 rows")
    settings = args.settings.read_text(encoding="utf-8")
    if re.search(r"^\s*prefill\.seed_budget\s*=", settings, re.MULTILINE):
        parser.error("the base settings must omit prefill.seed_budget")
    args.output.mkdir(parents=True)
    receipt = {"arms": {}}
    for rows, tag, enabled in cases():
        name = f"pp{rows}-{tag}"
        targets = ([r["tokens"] for r in receipt["arms"][f"pp{rows}-off-first"]["requests"]]
                   if tag.startswith("fixed-") else None)
        receipt["arms"][name] = run_arm(args, args.output / name, settings, prompts[str(rows)], enabled, targets)
        (args.output / "comparison.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    report = evaluate(receipt, args.context, args.seed_budget)
    stream_chat.save(args.output / "gate.json", report)
    print(json.dumps({"passed": report["passed"], "failures": report["failures"]}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
