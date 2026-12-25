# Benchmark

`run.py` measures InferSSD on one machine and one model, on Linux, macOS and Windows. It
launches the server as `inferssd serve` does, so the figures are what a user of that
machine gets. It reports the protocol of the published figures: the fixed
[512 and 4K prompts](prompts/README.md), 256 output tokens, and decode over output tokens
129–256. Metric definitions are in [Benchmark methodology](../../docs/benchmarks/methodology.md).

## Run it

You need Python 3.9 or newer and a checkout of this repository; Python's standard library
is enough.

Measure the installed InferSSD (the one `inferssd` runs):

```sh
python3 scripts/bench/run.py --model /path/to/model-00001-of-00004.gguf
```

On Windows use `py -3` or `python` in place of `python3`. The installed release is found
as the `inferssd` command finds it: `INFERSSD_RESOURCES`, else `INFERSSD_HOME`, else the
default install directory. The launch runs in the release's own Python and framework.

Measure a build of this checkout instead:

```sh
python3 scripts/bench/run.py --model /path/to/model.gguf --build build-linux-cuda
```

`--model` is a GGUF file, or the first shard of a split model. Useful options:

| Option | Effect |
| --- | --- |
| `--ple FILE` / `--shard FILE` | Pass extra GGUF shards of the model (for example a separate Engram table), comma separated, repeatable |
| `--tier 4096` | Run only this tier; repeat it for several (default: `512`, then `4096`) |
| `--memory-gib N` | Plan and hold the launch to N GiB, less than the machine has (more is refused) |
| `--context N` | Give the server N tokens of context instead of the launcher's choice |
| `--config numeric` | The reproducible configuration (all experts on the CPU, no read-ahead, fixed batch sizes) instead of the defaults |
| `--machine machine.json` | Launch with this machine profile as it is, instead of the one the launcher measured |
| `--set key=value` | Pass one typed setting to the launch |
| `--layer-events` | Record the engine's per-layer events and counters, which `inferssd serve` leaves off |
| `--timeout S` | Seconds one request may take (default 3600) |
| `--out DIR` | A new output directory (default `bench-<date>-<time>`) |

## What one run does

For each tier, the tool starts a fresh server through the framework's launcher, which
owns the server: it refuses a port that is already in use, waits for the server to be
healthy, and stops it after the request. Loading the model and the launcher's first
measurement of the machine happen before the request and are not part of its time.

The request is the prompt as one user message, rendered by the server's chat template
(`/apply-template`) with the least thinking the template offers. Its token IDs go to
`/completion` unchanged: greedy (top-k 1, seed 0), 256 tokens with EOS ignored, prompt
cache off, and the top five probabilities of every token. The context must hold the
rendered prompt and 256 tokens (`--context` sets it); the run fails if it does not. A
truncated reply, a missing token or probability record, a stop other than the length
limit, or counts that disagree with the request fail the run too, and so does a request
that takes longer than `--timeout` seconds through the end of its stream. A failed tier
is reported as failed and is not retried.

Ctrl+C, or a stop request to the tool, stops the server as Ctrl+C stops `inferssd serve`:
the launcher stops it and waits for its cleanup. The tiers that did not run are left out.

On Linux the tool drops the OS page cache before each launch when it may (as root, or
through `sudo -n`). Elsewhere the cache is left as it is. `cold_page_cache` in the
result says which happened.

## Results

The tool prints a Markdown table:

| Column | Meaning |
| --- | --- |
| Input tokens | The rendered prompt's token count |
| Prefill (tok/s) | Input tokens / the server's prompt time |
| Decode 129-256 (tok/s) | `128 / (T256 - T128)`, from the arrival times of output tokens 128 and 256 |
| TTFT (s) | From sending the completion request to the first token |
| Total (s) | From sending the completion request to the end of the stream |
| Load (s) | From starting the launcher to a healthy server |

Each tier's directory holds `result.json`: the request (the prompt's token IDs, every
output token with its probabilities and arrival time, the server's timings), the rates,
the launch the launcher chose (`strategy.json` digest and `settings.ssd`) and the
server's shutdown counters. With `--layer-events` it also holds the engine's per-layer
counters: bytes demanded and read, cache and VRAM hits, and wall, I/O-wait and compute
time by phase. The server's own logs and events are under `run/`; the server compresses
its log to `server.log.gz` when it stops. `summary.json` collects each tier's figures and
the engine's version.

The results contain local paths, and `run/` contains the generated text. Read them before
you share them.

## Report a result

Paste the printed table and say which machine it ran on: CPU, GPU, memory, the drive the
model is on, the OS and the GPU driver. Name the model file and its quantization. Attach
`summary.json` and the failed tier's `result.json` and `run/server.log.gz` if a tier failed.
To compare two builds on the same machine, use
[`scripts/dev/verify-local.py`](../../docs/development/pr-verification.md), which runs
this measurement for each side.
