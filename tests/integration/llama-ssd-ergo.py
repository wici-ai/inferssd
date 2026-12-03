# SPDX-License-Identifier: Apache-2.0
"""Compare resident and bounded SSD Ergo inference through the engine and launcher."""

import argparse
import hashlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

IO_STATS = re.compile(r"InferSSD SSD I/O (\{[^\n]*\})")
ROUTE = re.compile(
    r"InferSSD native SSD weights: gguf_bytes=(\d+), weight_budget_bytes=(\d+), architecture=ergo"
)
LOCAL = build_opener(ProxyHandler({}))


def request(port, path, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    url = f"http://127.0.0.1:{port}/{path}"
    with LOCAL.open(
        Request(url, data, {"Content-Type": "application/json"}), timeout=15
    ) as response:
        return json.load(response)


def stop(process):
    if process.poll() is not None:
        return
    try:
        if sys.platform == "win32":
            process.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            os.killpg(process.pid, signal.SIGINT)
        process.wait(timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/pid", str(process.pid), "/t", "/f"],
                check=False,
                timeout=10,
            )
        else:
            os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=10)


def run_model(
    binary,
    model,
    directory,
    name,
    vocabulary_size,
    weight_budget=None,
    *,
    check_chat=False,
):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    env = dict(
        os.environ,
        INFERSSD_SSD_STATS="1",
        INFERSSD_HOME=str(directory / "home"),
        LLAMA_ARG_LOG_VERBOSITY="4",
        LLAMA_ARG_THREADS="2",
        LLAMA_ARG_N_PARALLEL="1",
        LLAMA_ARG_DEVICE="none",
    )
    env.pop("INFERSSD_LLAMA_DIR", None)
    env.pop("INFERSSD_SSD_WEIGHT_BUDGET_BYTES", None)
    log = directory / f"{name}.log"
    command = [str(binary)]
    launched = name == "launcher"
    if launched:
        command.append("serve")
    if weight_budget is not None:
        command.extend(["--ssd-weight-budget-mib", str(weight_budget // (1024 * 1024))])
    command.extend(
        [
            "-m",
            str(model),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--context" if launched else "-c",
            "256",
            "--no-mmproj",
        ]
    )
    if not launched:
        command.extend(
            [
                "-ngl",
                "0",
                "--fit",
                "off",
                "--no-warmup",
                "--device",
                "none",
                "--no-repack",
            ]
        )
    captured = []
    chat_tokens = None
    startup_read_bytes = None
    with log.open("wb") as stream:
        process = subprocess.Popen(
            command,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP
            if sys.platform == "win32"
            else 0,
            start_new_session=sys.platform != "win32",
        )
        try:
            deadline = time.monotonic() + (900 if launched else 30)
            while True:
                if time.monotonic() >= deadline or process.poll() is not None:
                    raise RuntimeError(f"{name} server failed to start, see {log}")
                try:
                    if request(port, "health").get("status") == "ok":
                        break
                except (URLError, TimeoutError):
                    pass
                time.sleep(0.15)
            if name == "ssd":
                startup = log.read_text(encoding="utf-8", errors="replace")
                startup_entries = IO_STATS.findall(startup)
                startup_read_bytes = (
                    json.loads(startup_entries[-1])["direct_read_bytes"] if startup_entries else 0
                )
                if startup_read_bytes:
                    raise RuntimeError(
                        f"SSD startup read model weights with warmup disabled, see {log}"
                    )
            actual_vocab = request(port, "v1/models")["data"][0]["meta"]["n_vocab"]
            if actual_vocab < 7 or vocabulary_size not in (None, actual_vocab):
                raise RuntimeError(
                    f"{name} reported an unexpected vocabulary size: {actual_vocab}"
                )
            vocabulary_size = actual_vocab
            for n in (1, 7, 40, 95):
                ids = [2] + [4 + i * 17 % (vocabulary_size - 4) for i in range(1, n)]
                for step in (0, 1, 2):
                    if step:
                        ids.append(4 + step)
                    result = request(
                        port,
                        "completion",
                        {
                            "prompt": ids,
                            "n_predict": 1,
                            "n_probs": vocabulary_size,
                            "temperature": 0,
                            # A lone fallback byte may be incomplete UTF-8. Constrain
                            # output text while requesting the full pre-sampling probabilities.
                            "grammar": "root ::= [ -~]+",
                            "post_sampling_probs": False,
                            "return_tokens": True,
                            "cache_prompt": False,
                            "seed": 7,
                        },
                    )
                    if (
                        result["tokens_predicted"] != 1
                        or not result["completion_probabilities"]
                    ):
                        raise RuntimeError(
                            f"{name} did not return one token with probabilities"
                        )
                    captured.append(
                        {
                            key: result[key]
                            for key in ("tokens", "completion_probabilities")
                        }
                    )
            if check_chat:
                chat = request(
                    port,
                    "v1/chat/completions",
                    {
                        "messages": [
                            {
                                "role": "user",
                                "content": "Once upon a time\nContinue the story.",
                            },
                        ],
                        "max_tokens": 4,
                        "temperature": 0,
                        "grammar": "root ::= [ -~]+",
                        "seed": 7,
                    },
                )
                chat_tokens = chat["usage"]["completion_tokens"]
                if (
                    chat["choices"][0]["message"]["role"] != "assistant"
                    or not chat_tokens
                ):
                    raise RuntimeError(
                        f"{name} did not complete the multiline chat request"
                    )
            if name == "launcher":
                lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
                receipt = next(
                    (
                        json.loads(line)
                        for line in lines
                        if line.startswith('{"settings":')
                    ),
                    None,
                )
                if receipt is None or receipt.get("ssd_weights", {}).get(
                    "budget_mib"
                ) != (weight_budget // (1024 * 1024)):
                    raise RuntimeError(
                        f"installed launcher did not request the expected SSD budget, see {log}"
                    )
                engine_log = Path(receipt["settings"]).parent / "server.log"
                (directory / "launcher-engine.log").write_bytes(engine_log.read_bytes())
        finally:
            stop(process)
    evidence_log = directory / "launcher-engine.log" if name == "launcher" else log
    lines = evidence_log.read_text(encoding="utf-8", errors="replace")
    entries = [json.loads(line) for line in IO_STATS.findall(lines)]
    if name == "resident":
        if entries:
            raise RuntimeError("resident reference reported SSD reads")
        return captured, None, vocabulary_size, chat_tokens
    placement = ROUTE.search(lines)
    if (
        not placement
        or not 0 < int(placement[1]) <= model.stat().st_size
        or int(placement[2]) != weight_budget
    ):
        raise RuntimeError(
            f"{name} did not select the expected native Ergo weight path, see {log}"
        )
    if not entries:
        raise RuntimeError(f"{name} did not report SSD reads, see {log}")
    stats = entries[-1]
    if startup_read_bytes is not None:
        stats["startup_direct_read_bytes"] = startup_read_bytes
    if (
        stats["direct_read_bytes"] <= 0
        or not 0 < stats["peak_weight_bytes"] <= weight_budget
        or stats["weight_budget_bytes"] != weight_budget
    ):
        raise RuntimeError(
            f"{name} reported invalid direct SSD measurements, see {log}"
        )
    return captured, stats, vocabulary_size, chat_tokens


def compare_probabilities(reference, actual, logprob_tolerance):
    if len(reference) != len(actual):
        raise RuntimeError("inference returned a different number of sampled positions")
    largest = 0.0
    for left, right in zip(reference, actual):
        if left["tokens"] != right["tokens"]:
            raise RuntimeError("resident and streamed token IDs differ")
        left_probs, right_probs = (
            left["completion_probabilities"],
            right["completion_probabilities"],
        )
        if len(left_probs) != len(right_probs):
            raise RuntimeError("inference returned a different number of probability entries")
        for a, b in zip(left_probs, right_probs):
            a_by_id = {p["id"]: p["logprob"] for p in a["top_logprobs"]}
            b_by_id = {p["id"]: p["logprob"] for p in b["top_logprobs"]}
            if a_by_id.keys() != b_by_id.keys():
                raise RuntimeError(
                    "resident and streamed probability token sets differ"
                )
            largest = max(largest, abs(a["logprob"] - b["logprob"]))
            for token, score in a_by_id.items():
                largest = max(largest, abs(score - b_by_id[token]))
    if not largest <= logprob_tolerance:
        raise RuntimeError(
            f"resident and streamed log probabilities differ by {largest}"
        )
    return largest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server", type=Path, help="bundled inferssd-server binary")
    parser.add_argument(
        "model", type=Path, help="synthetic 4-layer Ergo GGUF from make-ergo-fixture.py"
    )
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--inferssd", type=Path, help="test the installed typed launcher too"
    )
    parser.add_argument(
        "--vocabulary-size", type=int, help="assert the GGUF vocabulary size"
    )
    parser.add_argument(
        "--check-chat",
        action="store_true",
        help="also test a new fixture's chat tokenizer",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    budget = 2 * 1024 * 1024
    if args.model.stat().st_size <= budget or (
        args.vocabulary_size is not None and args.vocabulary_size < 7
    ):
        parser.error(
            "the fixture must be larger than 2 MiB with at least 7 vocabulary entries"
        )
    server = args.server.resolve(strict=True)
    if server.stem != "inferssd-server":
        parser.error("supply the packaged native inferssd-server binary")
    model = args.model.absolute()
    resident, _, vocabulary_size, resident_chat = run_model(
        server,
        model,
        args.output,
        "resident",
        args.vocabulary_size,
        check_chat=args.check_chat,
    )
    streamed, direct, _, streamed_chat = run_model(
        server,
        model,
        args.output,
        "ssd",
        vocabulary_size,
        budget,
        check_chat=args.check_chat,
    )
    # Apple BLAS can compute resident BF16 matrix products with F32 inputs.
    # The CPU SSD backend uses the native BF16 dot kernel for file operands.
    tolerance = 0.02 if sys.platform == "darwin" else 0.0
    maximum_logprob_delta = compare_probabilities(resident, streamed, tolerance)
    evidence = {
        "model_bytes": args.model.stat().st_size,
        "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
        "positions_compared": len(resident),
        "vocab_size": vocabulary_size,
        "identical_tokens_and_probabilities": maximum_logprob_delta == 0,
        "identical_tokens": True,
        "maximum_logprob_delta": maximum_logprob_delta,
        "logprob_tolerance": tolerance,
        "ssd_io": direct,
    }
    if args.check_chat:
        evidence["chat_completion_tokens"] = {
            "resident": resident_chat,
            "ssd": streamed_chat,
        }
    if args.inferssd is not None:
        launched, launcher_stats, _, launcher_chat = run_model(
            args.inferssd.resolve(strict=True),
            model,
            args.output,
            "launcher",
            vocabulary_size,
            budget,
            check_chat=args.check_chat,
        )
        launcher_delta = compare_probabilities(resident, launched, tolerance)
        evidence["launcher_identical_tokens_and_probabilities"] = launcher_delta == 0
        evidence["launcher_maximum_logprob_delta"] = launcher_delta
        evidence["launcher_ssd_io"] = launcher_stats
        if args.check_chat:
            evidence["chat_completion_tokens"]["launcher"] = launcher_chat
    (args.output / "result.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
