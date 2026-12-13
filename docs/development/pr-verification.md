<!-- SPDX-License-Identifier: Apache-2.0 -->
# Pre-PR Verification Guide

This guide provides the concrete commands and device-comparison procedures linked from
[AGENTS.md](../../AGENTS.md). Run these checks on the candidate revision before marking a PR ready for review.

## Choose what to verify

Record the target `main` SHA, candidate SHA, and any uncommitted changes used in testing. Before spending device
time, inspect `git diff origin/main...HEAD` and trace the existing owners on `origin/main` (`git grep -n`).

### Evidence by kind of change

| Change | Evidence to collect before submission |
| --- | --- |
| Behavior fix | Run the original CLI or API reproducer on the baseline and candidate. Show the failure and corrected result. Add a regression test of the observable behavior, revert only the fix to verify the test fails for the original reason, and register eligible model-free native tests with `inferssd_ci_test`. |
| New model, backend, or multi-GPU capability | Exercise the new path with a focused fixture and on matching hardware where available. Complete a request with the target GGUF/quantization and use telemetry to verify the intended native path ran. Check an existing model, default config, and single-GPU path where affected. |
| Performance, placement, or changed default launch | Measure baseline and candidate on each affected device class available. Show a gain on claimed paths and no regression on other affected paths. For framework changes, compare derived launches offline first using frozen [machine profiles](../machine-profile.md); identical launches need no device run for launch derivation alone. |
| Documentation, tests, or tooling | Check relative links, examples, and commands against the target revision. Run changed tests or scripts with representative inputs. Documentation-only changes need no device run. |

### Local checks by changed area

| Changed code | Local checks to prioritize |
| --- | --- |
| Shared model, CPU, SSD store, or placement code | Exercise a representative existing model and the new case. Check both sides of any changed shape or placement threshold. Verify cache/I/O accounting and resource release along affected paths. |
| GPU kernels or multi-GPU code | Build the affected backend (shared `ggml-cuda` source also builds for HIP/ROCm). Check architecture guards and neighboring shapes/quantizations. Run a single-GPU control for multi-GPU changes and record target multi-GPU evidence where available. |
| Server or Python launcher | Verify public endpoint request/response shapes. Run `python3 -m pytest -q framework/tests/test_launch_platforms.py` for frozen cross-platform launch cases; inspect every changed launch argument before updating expectations. |

State explicitly which OSes, backends, and device classes you built and ran, and which still need coverage.

## One-command preflight and repository checks

Run the preflight script from the repository root before pushing or marking a PR ready:

```sh
python3 scripts/inferssd/preflight.py --title "area: summary"
```

Add `--tests` to also run the Python test suite, or `--gitleaks` to run `gitleaks` on `origin/main..HEAD` when
installed. The preflight checks diff whitespace, PR title, repository layout, module layering, public-content
hygiene (`scripts/public-scan.py`), and prints a scope summary.

For Python/framework checks directly (use Python 3.9 or 3.12 so recorded transcript checks run without skipping):

```sh
python3 -m pip install ./framework pytest
python3 -m pytest -q bench/tests framework/tests
```

On Windows, run `python -m pytest -q framework/tests` (`bench/tests` imports POSIX-only modules and runs in Linux
CI). For framework changes, also run the [Ruff and mypy checks](../../framework/README.md#development-checks).
See [.github/workflows](../../.github/workflows) for exact CI tool versions.

To inspect how InferSSD modified an upstream `llama.cpp` file, create the local `upstream` snapshot alias once:

```sh
git branch upstream 8884f8314ce8ea96d62cd602b6bbf7fc25758a09
git diff upstream:src/llama-vocab.cpp HEAD:engine/src/llama-vocab.cpp
```

## Native build and CI test suite

Configure the preset for the affected build and run its `ci`-labelled tests. On Linux, use a systemd user scope
to match CI's finite 8 GiB cgroup v2 memory limit (run `ctest` directly if your environment already enforces it):

```sh
cmake --preset linux-cpu -DGGML_NATIVE=OFF
cmake --build build-linux-cpu --target inferssd-ci-tests
ctest --test-dir build-linux-cpu -N -L ci
systemd-run --user --scope -p MemoryMax=8G -p MemorySwapMax=0 \
  ctest --test-dir build-linux-cpu --output-on-failure --no-tests=error -L ci
```

Confirm your new case appears in `-N -L ci` and executes without unexpected skips. See
[Test gates](../testing.md) for presets, resource prerequisites, and backend-specific fixtures.

## Compare inference on the same device

Build baseline (`main`) and candidate from source, each with its own Python environment. For a model smoke test,
set `BUILD_DIR` to the engine build and `MODEL` to the first local GGUF shard:

```sh
python3 scripts/engine-resources.py --build "$BUILD_DIR" --output engine-resources.json
inferssd cli --resources engine-resources.json -m "$MODEL" -p "What is 2 + 2?" -n 32
```

For base-vs-candidate comparisons, use fresh servers on the same device with the same frozen machine profile,
weights, prompt, generation length, and sampling settings. For SSD changes, choose a workload that reads routed
experts from SSD under defaults and confirm SSD activity in telemetry. See
[Deployment resources](../engine-resources.md) and [Benchmark methodology](../benchmark.md).

| Configuration | What to run and compare |
| --- | --- |
| Reproducible | Route experts to CPU (`--set vram.budget=0`), set `prefetch.depth=0`, `prefill.lookahead=0`, and `model.engram_prefetch=0`, disable prompt reuse, and pin context/batch/microbatch/draft length (automated review uses 4096 context, 512 batch/microbatch). Compare token IDs and logprobs bit for bit, plus expert routes and demanded bytes. |
| Default | Run user defaults on the same device. Record TTFT, decode rate, demand/read bytes, read requests, cache hits, GPU/VRAM expert activity, per-layer `wall_us`/`wait_io_us`/`compute_us`, and page-cache state. Repeat in both run orders to confirm speedups or investigate unexplained slowdowns. |

Use the [benchmark client](../../bench/README.md#record-one-short-chat) to capture and compare outputs:

```sh
python3 bench/stream_chat.py --prompt bench/prompts/prompt-512.txt \
  --input-tokens "$INPUT_TOKENS" --output-tokens 256 --output "$RESULT"
python3 bench/compare_outputs.py base/result.json candidate/result.json --output comparison.json
```

Attribute any numerical difference or timing delta according to
[Numerical correctness and performance attribution](../../AGENTS.md#numerical-correctness-and-performance-attribution).

## Prepare and update the PR description

Fill out the [PR template](../../.github/pull_request_template.md) in English with:
- expected vs. observed behavior, root cause, and which existing `main` mechanism was extended;
- base and tested commit SHAs, exact commands, and shareable results;
- OS, public device class, backend, model/quantization, workload, and cache state for hardware runs;
- any remaining hardware coverage gaps and the exact command/device class needed to close them;
- third-party license/commit attribution in [NOTICE](../../NOTICE) or
  [engine/models/templates/README.md](../../engine/models/templates/README.md) where applicable.

When updating a PR after review, verify that the PR description matches the latest diff and label every rerun
result with the revision actually tested.
