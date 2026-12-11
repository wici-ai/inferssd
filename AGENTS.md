<!-- SPDX-License-Identifier: Apache-2.0 -->
# Preparing an InferSSD pull request

Run the checks below on the candidate you intend to submit. Use the hardware available to you to exercise the changed path. After the PR opens, hosted CI checks the submitted revision and the device reviewer independently selects platforms from the diff. Record any remaining hardware coverage in the PR.

## Choose what to verify

Use a short branch name without a slash and keep the PR to one concern. Record the target `main` SHA, candidate SHA and any uncommitted changes used in testing. Inspect the diff against the merge base and trace the existing implementation on `main`. Fix the cause in the layer that owns it, reuse the existing runtime and placement policy, and check the callers and backends that share the code. Follow the published model architecture and quantization recipe. Discuss new models, runtime policies and broad interface changes in an issue first. [Contribution guide](CONTRIBUTING.md)

| Change | Evidence to collect before submission |
| --- | --- |
| Behavior fix | Run the original CLI or API reproducer on the baseline and the candidate. Show the first failure and the corrected result. Add a test of the observable behavior, keep that test in place while reverting just the fix, and check it fails for the original reason. Register eligible model-free native tests with `inferssd_ci_test`. |
| New model, backend or multi-GPU capability | Exercise the new path with a focused fixture and on matching hardware where available. For model support, complete a request with the target GGUF and quantization. Use telemetry to verify the intended path ran. Check an existing model, the default configuration and the single-GPU path where affected. |
| Performance, placement or a changed default launch | Measure the baseline and candidate on each affected device class available. Show a gain on the paths claimed to improve and check other affected paths for slowdowns. For framework changes, first compare the derived launches offline using the same frozen machine profiles. Identical launches need no device run for launch derivation alone. Benchmark changed launches. [Machine profiles](docs/machine-profile.md) |
| Documentation, tests or tooling | Check links, examples and commands against the target revision. Run changed tests or tools with representative inputs. A documentation-only change needs no device run. |

Combine rows when more than one applies. Before spending device time, inspect the proposed diff (`git diff origin/main...HEAD`). Look up the existing function with `git grep -n` on `origin/main` and trace its callers. Extend the existing scheduler, launcher or placement policy where it owns the decision. A new flag or fallback that bypasses that owner can mask the original defect. Check whether existing callers, including callers that omit a new option, still get their previous behavior.

| Changed code | Local checks to prioritize |
| --- | --- |
| Shared model, CPU, SSD store or placement code | Exercise a representative existing model and the new case. Check both sides of a changed shape or placement threshold. For cache or I/O changes, verify accounting and resource release along the affected path. |
| GPU kernels or multi-GPU code | Build the affected backend. Shared CUDA source also builds for HIP. Check architecture guards and neighboring shapes or quantizations on available hardware. Run a single-GPU control for a multi-GPU change and record target multi-GPU evidence where available. |
| Server or Python launcher | Check existing request and response shapes at the public endpoint. For launch changes, run `python -m pytest -q framework/tests/test_launch_platforms.py` to exercise frozen cross-platform cases. Inspect any changed launch arguments before updating expected results. |

Name the operating systems, backends and device classes you built for, those you ran and those still awaiting a matching device. A missing device still permits checks such as a cross-platform launch fixture, a backend compile or a CPU reference comparison.

## Run repository checks

Run from the repository root with the candidate framework installed in a clean Python environment. Python 3.9 or 3.12 exercises the recorded transcript tests. Use the target branch's [contribution checks](CONTRIBUTING.md#checks) and [CI workflows](.github/workflows) for tool versions and platform-specific commands.

```sh
python3 -m pip install ./framework pytest
python3 -m pytest -q bench/tests framework/tests
python3 scripts/inferssd/check-layering.py
python3 scripts/inferssd/check-layout.py
```

On Windows, install with `python -m pip install ./framework pytest` and run `python -m pytest -q framework/tests`. The bench tests need POSIX. For framework changes, also run the [Ruff and mypy checks](framework/README.md#development-checks).

For native changes, configure the preset for the affected build and run its registered tests. This Linux example uses a systemd user scope to give the RAM cache tests the same finite cgroup v2 limits as CI. Run the CTest command directly if your test environment already enforces these limits.

```sh
cmake --preset linux-cpu -DGGML_NATIVE=OFF
cmake --build build-linux-cpu --target inferssd-ci-tests
ctest --test-dir build-linux-cpu -N -L ci
systemd-run --user --scope -p MemoryMax=8G -p MemorySwapMax=0 \
  ctest --test-dir build-linux-cpu --output-on-failure --no-tests=error -L ci
```

Confirm the listing includes the intended new case, then check its result in the run. Missing binaries, an empty selection and unexpected skips leave the gate incomplete even if the command exits successfully. Build the affected backend and run its applicable device tests on matching hardware. The [test guide](docs/testing.md) describes presets, resource prerequisites and backend-specific fixtures.

## Compare inference on the same device

Build the baseline and candidate from source. Install each revision's framework in its own environment. For a model smoke test, set `BUILD_DIR` to that revision's engine build and `MODEL` to the first local GGUF shard. From each checkout run:

```sh
python3 scripts/engine-resources.py --build "$BUILD_DIR" --output engine-resources.json
inferssd cli --resources engine-resources.json -m "$MODEL" -p "What is 2 + 2?" -n 32
```

For a server or model-specific bug, replay the original request with its model, quantization and settings. For comparisons use a fresh server per run, the same frozen machine profile, weights, prompt, generation length and sampling parameters. For SSD changes, choose a workload that reads routed experts from SSD under defaults and confirm the activity in telemetry. [Engine resources](docs/engine-resources.md) · [Benchmark methodology](docs/benchmark.md)

| Run | What to compare |
| --- | --- |
| Reproducible configuration | Route experts to the CPU with `--set vram.budget=0`. Set `prefetch.depth`, `prefill.lookahead` and `model.engram_prefetch` to zero. Disable prompt reuse. Fix the context, batch, microbatch and active draft length on both sides and verify them in the launch receipts. Device review uses a 4096-token context and 512-token batch and microbatch. Compare token IDs and logprobs bit for bit, plus routes and demanded bytes, for existing behavior. |
| Default configuration | Run the user configuration on the same device. Record TTFT, decode rate, demand and read bytes, read requests, cache hits and GPU expert activity. Record page-cache state. Repeat in both run orders to confirm gains or investigate unexplained slowdowns. Use baseline variation and the counters to explain timing changes. |

For a short request, the [benchmark client](bench/README.md#record-one-short-chat) records input IDs, output IDs and pre-sampling probabilities. Run it against each revision's local server. Set `INPUT_TOKENS` to the actual token count from the model's chat template and `RESULT` to a fresh result path (`base/result.json` or `candidate/result.json`). Then compare the two records.

```sh
python3 bench/stream_chat.py --prompt bench/prompts/prompt-512.txt \
  --input-tokens "$INPUT_TOKENS" --output-tokens 256 --output "$RESULT"
python3 bench/compare_outputs.py base/result.json candidate/result.json --output comparison.json
```

For an unchanged reproducible path, expect `"exact": true` and matching deterministic work counters. Under defaults, check existing paths for increased work and timing regressions. If default outputs differ, check whether the difference disappears under the reproducible configuration and whether telemetry shows a placement change. If it persists, locate the first divergent operation. For an intentional same-precision kernel change, verify that reverting it restores equality, run `test-backend-ops` and measure the gain. Reduced precision needs an upstream implementation on that backend or an official model recipe. For a numerical fix, compare with a known-good reference on the same backend and show that the regression test catches the original error.

Investigate a slowdown using per-layer compute and I/O wait time alongside requests, bytes and cache hits. Rerun the baseline against itself if the timings vary. A fixed percentage alone cannot explain a change. Resolve new failures, unexplained numerical differences and regressions before claiming a pass. For a failure also present on `main`, report the baseline evidence and its impact on the claim.

## Prepare the PR description

Use the [PR template](.github/pull_request_template.md). Give the expected and observed behavior, cause, base and tested revisions, exact commands and results. For hardware runs include OS, device class, backend, model/quantization and settings. Include the workload and cache state for timing claims. For each missing check, say what blocked it and which command and device would close the gap. Use English and shareable logs. Check new file headers, third-party notices and documentation against the [contribution guide](CONTRIBUTING.md). For a llama.cpp fix, show the InferSSD impact and whether current upstream exhibits it.

Set `PR_TITLE` to the actual proposed title and check it locally. Once the candidate is committed, scan its commit range. These examples assume `origin/main` tracks the target project and the local `upstream` snapshot alias has been created as described in the contribution guide.

```sh
python3 scripts/check-pr-title.py "$PR_TITLE"
python3 scripts/public-scan.py --skip upstream --ref "$(git branch --show-current)" origin/main..HEAD
gitleaks git --log-opts="origin/main..HEAD"
```

When updating a PR after review, compare the final diff with the PR description. For each finding, rerun the affected checks and label results with the revision actually tested.
