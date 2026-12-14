# Pre-PR Verification Guide

This guide documents the one-command local verification scripts and device-comparison procedures linked from
[AGENTS.md](../../AGENTS.md). Run the applicable scripts on the candidate revision before marking a PR ready for review.

## Choose what to verify

Record the target base SHA, candidate SHA, and any uncommitted changes used in testing. Before spending device
time, inspect `git diff origin/main...HEAD` (or `<base>...HEAD` for a stacked PR) and trace the existing owners on
`origin/main` (`git grep -n`).

### Evidence by kind of change

| Change | Evidence to collect before submission |
| --- | --- |
| Behavior fix | Run the original CLI or API reproducer on the baseline and candidate. Show the failure and corrected result. Add a regression test of the observable behavior, revert only the fix to verify the test fails for the original reason, and register eligible model-free native tests with `inferssd_ci_test`. |
| New model, backend, or multi-GPU capability | Exercise the new path with a focused fixture and on matching hardware where available. Complete a request with the target GGUF/quantization and use telemetry to verify the intended native path ran. Check an existing model, default config, and single-GPU path where affected. |
| Performance, placement, or changed default launch | Measure baseline and candidate on each affected device class available. Show a gain on claimed paths and no regression on other affected paths. For framework changes, compare derived launches offline first using frozen [machine profiles](../reference/machine-profile.md); identical launches need no device run for launch derivation alone. |
| Documentation, tests, or tooling | Check relative links, examples, and commands against the target revision. Run changed tests or scripts with representative inputs. Documentation-only changes need no device run. |

### Local checks by changed area

| Changed code | Local checks to prioritize |
| --- | --- |
| Shared model, CPU, SSD store, or placement code | Exercise a representative existing model and the new case. Check both sides of any changed shape or placement threshold. Verify cache/I/O accounting and resource release along affected paths. |
| GPU kernels or multi-GPU code | Build the affected backend (shared `ggml-cuda` source also builds for HIP/ROCm). Check architecture guards and neighboring shapes/quantizations. Run a single-GPU control for multi-GPU changes and record target multi-GPU evidence where available. |
| Server or Python launcher | Verify public endpoint request/response shapes. Run `python3 -m pytest -q framework/tests/test_launch_platforms.py` for frozen cross-platform launch cases; inspect every changed launch argument before updating expectations. |

State explicitly which OSes, backends, and device classes you built and ran, and which still need coverage.

## 1. Repository preflight and Python CI suite

Run the preflight script from the repository root before pushing or marking a PR ready:

```sh
python3 scripts/dev/preflight.py --title "area: summary"
```

This checks diff whitespace (working tree, staged, `<base>...HEAD`), PR title, repository layout (including nested
forbidden AI instruction files), module layering, public-content hygiene on both committed history and uncommitted
edits, and all fast repository script unit tests.

- Add **`--python`** to run the full Python CI suite (`ruff check`, `ruff format --check framework`, `mypy`, and
  `pytest` across `bench/tests`, `framework/tests`, and POSIX Mac-measurement tests):

```sh
python3 scripts/dev/preflight.py --title "area: summary" --python
```

- Add `--shellcheck` or `--gitleaks` to also run those scanners when installed. Use `--base <ref>` for stacked PRs.
- Use Python 3.9 or 3.12 when testing framework transcripts so recorded transcript checks run without skipping
  (see [framework/README.md](../../framework/README.md#development-checks)).

To inspect how InferSSD modified an upstream `llama.cpp` file, create the local `upstream` snapshot alias once:

```sh
git branch upstream 8884f8314ce8ea96d62cd602b6bbf7fc25758a09
git diff upstream:src/llama-vocab.cpp HEAD:engine/src/llama-vocab.cpp
```

## 2. Native build and CI test suite

Use the one-command native build and `ctest -L ci` wrapper (defaults to `linux-cpu`, `macos-metal`, or
`windows-llvm`, and automatically wraps Linux `ctest` in an 8 GiB `systemd-run --user --scope` cgroup v2 limit
when available):

```sh
python3 scripts/dev/check-native.py --preset linux-cpu --cmake-arg=-DGGML_NATIVE=OFF
```

Available InferSSD presets in [CMakePresets.json](../../CMakePresets.json): `linux-cpu`, `linux-cuda`, `linux-rocm`,
`linux-vulkan`, `macos-metal`, `windows-llvm`, `windows-cuda`, `windows-vulkan`. Use `--ctest-regex <pattern>` while
iterating, and run the full `-L ci` suite before marking the PR ready. Confirm your new case appears in `-N -L ci`
and executes without unexpected skips. See [Test gates](testing.md) for backend fixtures and resource prerequisites.

## 3. Verify inference on the same device (A/B compare + E2E functional & long prompt)

Use the unified cross-platform verifier ([scripts/dev/verify-local.py](../../scripts/dev/verify-local.py)) before
marking runtime, engine, server, model, or placement PRs ready for review. With both `--base-build` and
`--candidate-build`, it runs two cleanly separated phases in one command:

```sh
python3 scripts/dev/verify-local.py \
  --base-build /path/to/build-main \
  --candidate-build /path/to/build-pr \
  --model /path/to/model-00001-of-N.gguf \
  --both-orders
```

- Pass `--mode e2e` (or omit `--base-build`) to run only Phase 2 against `--candidate-build` while iterating, or
  `--mode compare` to run only Phase 1 A/B comparison.
- Pass `--base-framework` / `--candidate-framework` when framework code changed (or `--base-engine` /
  `--candidate-engine` / `--base-resources` / `--candidate-resources` to override per-side source trees or engine
  descriptors; otherwise each side infers its own source tree from `CMakeCache.txt` or its framework tree).
- Pass `--machine /path/to/machine.json` to reuse a frozen profile, `--mtp` / `--draft-model PATH` when changing
  speculative/MTP paths, and `--mmproj PATH` when changing multimodal/vision paths.
- Outputs a copy-pasteable Markdown summary covering both phases and `verification.json`.

### Phase 1: Base vs. candidate A/B comparison (`512` default)

Runs fresh owned servers per arm on the same frozen `machine.json` using the short fixed prompt
([bench/prompts/prompt-512.txt](../../bench/prompts/prompt-512.txt)) so decode throughput and numerical checks stay
fast and low-noise:

| Configuration | What is run and compared |
| --- | --- |
| `numeric` (reproducible) | Routes experts to CPU (`vram.budget=0`), disables prefetch/lookahead/engram prefetch and prompt cache, pins `--batch 512 --ubatch 512`, draft length (`speculative.n_min=3, speculative.n_max=3`), and shared `--context` (`4096` for `512`, auto-scaled for longer custom `--prompt-tier` or overridden via `--numeric-context`). Compares token IDs and top-5 logprobs bitwise, plus expert routes and demanded bytes. |
| `default` | Runs user defaults on the same device. Records TTFT, prompt/decode times, `demand_bytes`, `read_bytes`, `read_requests`, `cache_hits`/`misses`, `vram_hits`, per-layer `wall_us`/`wait_io_us`/`compute_us` split by `prefill`/`decode`, `launch_equal`/`launch_diff`, and `cold_page_cache`. `--both-orders` repeats in `candidate -> base` order. |

### Phase 2: Candidate single-server E2E functional & mandatory long-prompt checks (`-np 1`)

Starts one owned candidate server (with an isolated run-local prompt cache and context sized for the selected long
prompt) and runs single-slot runtime scenarios that a single 512-token request does not reach:

| Scenario | What it verifies |
| --- | --- |
| `stream_contract` | Full SSE stream, top-5 logprob, and final-count protocol on `prompt-512.txt` via `bench/stream_chat.py`. |
| `tool_and_grammar` | Streaming `/v1/chat/completions` tool schema + `json_schema` structured output with regex shorthand escapes (`\d`, `\w`, `\s`), plus `/v1/responses` (`additional_tools` and call-less `function_call_output`). |
| `prefix_cache_multiturn` | Multi-turn `cache_prompt: true` reuse asserting `cached_tokens > 0` on turn 2, plus `reasoning_effort` (`low` / `high`) switching on the same prefix. |
| `cancel_and_slot_hygiene` | Mid-stream client socket drop after receiving a non-terminal generation chunk, followed immediately by normal recovery and verified foreground prefix continuity (`cached_tokens` exceeding the template prefix shared with recovery). |
| `concurrent_queue_and_cancel` | Two simultaneous streaming requests plus a mid-stream abort while a second request is concurrently in flight/queued; asserts completion and isolation without assuming parallel timing overlap (covers queuing under `-np 1` and multi-slot concurrency when enabled). |
| `long_prompt` (mandatory) | `--long-prompt auto` (default) inspects `git diff <base>...HEAD` (failing explicitly if the base ref cannot be resolved, and checking both sides of renames): selects **`36k`** ([prompt-36864.txt](../../bench/prompts/prompt-36864.txt), rendering `> 32,768` tokens — crossing 8K KV growth/spill, 16K Metal 2 GiB, ~23K Vulkan 1 GiB, and 32,768 KV/CUDA/Vulkan/Metal thresholds) whenever `engine/ggml/` or `engine/src/` changed, and **`4k`** ([prompt-4096.txt](../../bench/prompts/prompt-4096.txt), exercising multi-ubatch and `prefill_refit`) otherwise. Validates explicit `n_ctx` headroom and fails if `ssd.prefill.graph` shows any multi-token `ubatch<=1` fallback. |
| `mtp_multiturn` (`--mtp` / `--draft-model`) | Two consecutive default-adaptive-draft turns verifying non-zero speculative drafting (`timings.draft_n > 0`, valid `draft_n_accepted`), drafter KV cleanup, and zero aborts. |
| `vision_prefix` (`--mmproj`) | Embedded 16×16 PNG multimodal turn plus text follow-up turn. |

For formal 256-token single-tier recordings (`512` and `4096`), you can also drive a running server directly with
[bench/final_chat.py](../../bench/final_chat.py) and compare outputs with [bench/compare_outputs.py](../../bench/compare_outputs.py):

```sh
python3 bench/final_chat.py --url http://127.0.0.1:8080 --tier 512 --output base/result.json
python3 bench/final_chat.py --url http://127.0.0.1:8080 --tier 512 --output candidate/result.json
python3 bench/compare_outputs.py base/result.json candidate/result.json --output comparison.json
```

Attribute every numerical difference and timing/counter delta according to
[Numerical and performance attribution](../../AGENTS.md#numerical-and-performance-attribution).

## 4. Prepare and update the PR description

Fill out the [PR template](../../.github/pull_request_template.md) in English with:
- expected vs. observed behavior, root cause, and which existing `main` mechanism was extended;
- base and tested commit SHAs, exact commands, and shareable results;
- OS, public device class, backend, model/quantization, workload, and cache state for hardware runs;
- any remaining hardware coverage gaps and the exact command/device class needed to close them;
- third-party license/commit attribution in [NOTICE](../../NOTICE) or
  [engine/models/templates/README.md](../../engine/models/templates/README.md) where applicable.

When updating a PR after review, verify that the PR description matches the latest diff and label every rerun
result with the revision actually tested.
