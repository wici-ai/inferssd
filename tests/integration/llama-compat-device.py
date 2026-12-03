# SPDX-License-Identifier: Apache-2.0
"""Test an installed InferSSD package with real GGUFs on a macOS or Windows device."""

import argparse
import json
import math
import os
import platform
import signal
import socket
import subprocess
import sys
import time
import wave
from array import array
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

EMBEDDING = "ggml-org/embeddinggemma-2-GGUF:Q8_0"
SPEECH = "ggml-org/Kokoro-82M-GGUF"
SMALL_TEXT = "ggml-org/models-moved"
SMALL_TEXT_REVISION = "499bc8821c6b12b4e53c5bffcb21ec206f212d81"
SMALL_TEXT_FILE = "tinyllamas/stories260K.gguf"
SMALL_SPEECH = "ggml-org/tiny-voca-GGUF"
SMALL_SPEECH_REVISION = "cd50a37f77b8b75923624e1d70f9ea202fe4e969"
LOCAL = build_opener(ProxyHandler({}))


def request(port, path, data=None):
    url = f"http://127.0.0.1:{port}/{path}"
    encoded = json.dumps(data).encode() if data is not None else None
    with LOCAL.open(
        Request(url, encoded, {"Content-Type": "application/json"}), timeout=5
    ) as res:
        return json.load(res)


def server_query(command, arguments, work, env, name, path, payload):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    log = work / f"{name}.log"
    argv = [command, *arguments, "--port", str(port)]
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
    with log.open("wb") as output:
        process = subprocess.Popen(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            env=env,
            creationflags=flags,
        )
        try:
            deadline = time.monotonic() + 300
            while time.monotonic() < deadline and process.poll() is None:
                try:
                    if request(port, "health").get("status") == "ok":
                        break
                except OSError:
                    time.sleep(0.25)
            else:
                raise RuntimeError(f"{name} did not start; see {log}")
            return request(port, path, payload)
        finally:
            if process.poll() is None:
                try:
                    interrupt = (
                        signal.CTRL_BREAK_EVENT
                        if sys.platform == "win32"
                        else signal.SIGINT
                    )
                    process.send_signal(interrupt)
                    process.wait(timeout=20)
                except (OSError, subprocess.TimeoutExpired):
                    if sys.platform == "win32":
                        subprocess.run(
                            ["taskkill", "/pid", str(process.pid), "/t", "/f"],
                            check=False,
                        )
                    else:
                        process.kill()
                    process.wait(timeout=10)


def embeddings(command, arguments, work, env, name):
    payload = {"input": ["an apple on a table", "a car on a road"]}
    result = server_query(command, arguments, work, env, name, "v1/embeddings", payload)
    vectors = [row["embedding"] for row in result["data"]]
    if (
        len(vectors) != 2
        or vectors[0] == vectors[1]
        or any(
            len(v) != 768 or not all(math.isfinite(x) for x in v) or not any(v)
            for v in vectors
        )
    ):
        raise RuntimeError(
            f"{name} did not return distinct finite 768-dimensional vectors"
        )
    return vectors


def embedding_test(command, work, env):
    first = embeddings(
        command,
        ["serve", "-hf", EMBEDDING, "--no-mmproj", "--embedding", "--context", "512"],
        work,
        env,
        "embedding-cold",
    )
    cached = embeddings(
        command,
        [
            "llama",
            "serve",
            "-hf",
            EMBEDDING,
            "--offline",
            "--no-mmproj",
            "--embedding",
            "-c",
            "512",
        ],
        work,
        env,
        "embedding-offline",
    )
    if any(abs(x - y) > 1e-5 for a, b in zip(first, cached) for x, y in zip(a, b)):
        raise RuntimeError("offline embeddings differ from the cold run")
    return {"model": EMBEDDING, "dimensions": 768, "cold_and_offline_match": True}


def speech_test(command, work, env, model, source, voice):
    audio = work / "speech.wav"
    argv = [
        command,
        "llama",
        "tts",
        *source,
        "-p",
        "Testing local speech generation.",
        "--tts-voice",
        voice,
        "--output",
        str(audio),
    ]
    with (work / "speech.log").open("wb") as output:
        subprocess.run(
            argv,
            env=env,
            stdout=output,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=300,
        )
    with wave.open(str(audio)) as stream:
        sample_rate, frames = stream.getframerate(), stream.getnframes()
        if frames < sample_rate // 4 or stream.getsampwidth() != 2:
            raise RuntimeError("speech model did not produce audio samples")
        samples = array("h", stream.readframes(frames))
        if sys.byteorder == "big":
            samples.byteswap()
        if max(map(abs, samples), default=0) < 16:
            raise RuntimeError("speech model produced a silent waveform")
    return {"model": model, "sample_rate": sample_rate, "frames": frames}


def compact_test(command, work, env):
    from inferssd.app.hub import download

    models = work / "models"
    text = server_query(
        command,
        [
            "serve",
            "-hf",
            SMALL_TEXT,
            "-hff",
            SMALL_TEXT_FILE,
            "--revision",
            SMALL_TEXT_REVISION,
            "--model-dir",
            str(models),
            "--no-mmproj",
            "--context",
            "128",
        ],
        work,
        env,
        "completion",
        "completion",
        {"prompt": "Once upon a time", "n_predict": 8, "temperature": 0},
    )
    if not text.get("content", "").strip() or not text.get("tokens_predicted", 0):
        raise RuntimeError("the pinned Hugging Face model did not generate text")
    fetched = download(SMALL_SPEECH, SMALL_SPEECH_REVISION, models)
    if fetched.projector is None:
        raise RuntimeError("the pinned speech model had no projector")
    spoken = speech_test(
        command,
        work,
        env,
        SMALL_SPEECH,
        ["-m", str(fetched.model), "--mmproj", str(fetched.projector), "--offline"],
        "F2",
    )
    return {
        "completion": {
            "model": SMALL_TEXT,
            "revision": SMALL_TEXT_REVISION,
            "file": SMALL_TEXT_FILE,
            "tokens": text["tokens_predicted"],
        },
        "speech": dict(spoken, revision=SMALL_SPEECH_REVISION, offline=True),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", type=Path, help="installed inferssd executable")
    parser.add_argument(
        "evidence", type=Path, help="a new directory for caches and receipts"
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        help="test small, pinned text and speech GGUFs",
    )
    args = parser.parse_args()
    command = str(args.command.resolve(strict=True))
    work = args.evidence.resolve()
    work.mkdir()
    env = dict(
        os.environ, HF_HUB_CACHE=str(work / "hub"), INFERSSD_HOME=str(work / "data")
    )
    env.pop("INFERSSD_LLAMA_DIR", None)
    version = subprocess.check_output(
        [command, "llama", "version"],
        stderr=subprocess.STDOUT,
        env=env,
        text=True,
        timeout=30,
    ).strip()
    report = {
        "platform": platform.system(),
        "machine": platform.machine(),
        "runtime": version,
    }
    if args.compact:
        report.update(compact_test(command, work, env))
    else:
        report["embedding"] = embedding_test(command, work, env)
        report["speech"] = speech_test(
            command, work, env, SPEECH, ["-hf", SPEECH], "af_heart"
        )
    result = json.dumps(report, indent=2) + "\n"
    (work / "result.json").write_text(result, encoding="utf-8")
    print(result, end="")


if __name__ == "__main__":
    main()
