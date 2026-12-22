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
| Behavior fix | Run the original CLI or API reproducer on the baseline and candidate. Show the failure and corrected result. Add a regression test of the observable behavior, revert only the fix to verify the test fails for the original reason, and place the test as [Where a test goes](testing.md#where-a-test-goes) says. |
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
  `pytest` across `framework/tests`):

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

## 3. Verify inference on the same device (A/B compare + end-to-end user scenarios)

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
  `--mode compare` to run only Phase 1 A/B comparison. `--only-e2e-scenario NAME` (repeatable) runs only the named
  Phase 2 scenarios on that one server; the summary marks such a run as a focused retry, and it does not replace
  the full run.
- Pass `--base-framework` / `--candidate-framework` when framework code changed (or `--base-engine` /
  `--candidate-engine` / `--base-resources` / `--candidate-resources` to override per-side source trees or engine
  descriptors; otherwise each side infers its own source tree from `CMakeCache.txt` or its framework tree).
- Pass `--machine /path/to/machine.json` to reuse a frozen profile, `--mtp` / `--draft-model PATH` when changing
  speculative/MTP paths, and `--mmproj PATH` when changing multimodal/vision paths.
- Outputs a copy-pasteable Markdown summary covering both phases and `verification.json`.

### Phase 1: Base vs. candidate A/B comparison (`512` default)

Runs fresh owned servers per arm on the same frozen `machine.json` using the short fixed prompt
([scripts/bench/prompts/prompt-512.txt](../../scripts/bench/prompts/prompt-512.txt)) so decode throughput and numerical checks stay
fast and low-noise:

| Configuration | What is run and compared |
| --- | --- |
| `numeric` (reproducible) | Routes experts to CPU (`vram.budget=0`), disables prefetch/lookahead/engram prefetch and prompt cache, pins `--batch 512 --ubatch 512`, draft length (`speculative.n_min=3, speculative.n_max=3`), and shared `--context` (`4096` for `512`, auto-scaled for longer custom `--prompt-tier` or overridden via `--numeric-context`). Compares token IDs and top-5 logprobs bitwise, plus expert routes and demanded bytes. |
| `default` | Runs user defaults on the same device. Records TTFT, prompt/decode times, `demand_bytes`, `read_bytes`, `read_requests`, `cache_hits`/`misses`, `vram_hits`, per-layer `wall_us`/`wait_io_us`/`compute_us` split by `prefill`/`decode`, `launch_equal`/`launch_diff`, and `cold_page_cache`. `--both-orders` repeats in `candidate -> base` order. |

### Phase 2: Candidate single-server E2E checks (`-np 1`)

Starts one owned candidate server (with an isolated run-local prompt cache and the launcher's default maximum context
for the model and device, optionally overridden via `--e2e-context`) and always runs, across Linux, macOS, and
Windows, five scenarios, one for each thing users do with a real model: a coding agent's session, a coding agent's
session with structured output, cancelling one session and coming back to another, a long document in a new
conversation, and a chat client calling a tool. They are built from the real client traces in
[scripts/dev/traces/](../../scripts/dev/traces/README.md). What a native test checks without a model is left to it:
the effort settings of the three request formats, for example, are `test-server-reasoning-effort`'s. Exact rendered
token counts depend on the model tokenizer and chat template.

| Scenario | What it verifies |
| --- | --- |
| `claude_code_trace` | Replays [claude-code-multiturn.json](../../scripts/dev/traces/claude-code-multiturn.json) (`turn1_initial` ~15.5K tok and `turn2_tool_result` ~16.4K tok) on `/v1/messages` with real Claude Code headers, billing/system blocks, 12 tool schemas, and multi-turn `Read` `tool_use`/`tool_result` asserting conversation prefix-cache reuse (`>80%` of turn 1 and above minimal template tokens) on turn 2. |
| `codex_cli_trace` | Replays [codex-cli-multiturn.json](../../scripts/dev/traces/codex-cli-multiturn.json) (`turn1_initial` ~14K tok, `turn2_tool_result` ~15K tok, and `turn3_output_schema` ~14K tok) on `/v1/responses` with real Codex CLI headers, 8 function/namespace tools, multi-turn `exec_command` `function_call`/`function_call_output` asserting prefix-cache reuse (`>80%` of turn 1) on turn 2, and a real `codex exec --output-schema` `text.format` `json_schema` turn verifying `response.created` ID binding and streamed `output_text` delta reconstruction against the completed JSON with regex escapes (`\d`, `\s`). |
| `concurrent_cancel_and_cache` | Runs both real traces concurrently: aborts an active Claude Code `turn1_initial` (`/v1/messages`) stream mid-generation while Codex CLI `turn2_tool_result` (`/v1/responses`) is queued, verifies clean slot release and distinct stream ID/token accounting for Codex, then replays Claude Code `turn2_tool_result` to confirm its prefix cache survived cancellation and protocol switching. |
| `long_document` | A long document pasted into a new conversation, then a follow-up: every text of Claude Code's `turn3_long` (~60K–75K tokens) in one `/v1/chat/completions` user message with nothing cached, so the whole document is prefilled at once and the prefill plans its batches from an empty cache (crossing 8K KV growth, 16K Metal 2 GiB, ~23K Vulkan 1 GiB, and 32,768 KV/CUDA/Vulkan/Metal boundaries). Reads actual server `n_ctx` from `/props`, failing explicitly with it if a small-memory device cannot hold the document, and asserts more than 32,768 uncached and at most 1,024 cached tokens on the first request; the short follow-up must reuse `>80%` of it. Post-session verification also fails if `ssd.prefill.graph` shows any multi-token `ubatch<=1` fallback. |
| `chat_completions` | Finds the served model alias in `/v1/models` and streams one schema-forced tool call. Checks the first fragment's ID, type and name, the reconstructed arguments, `finish_reason` of `tool_calls`, usage and `[DONE]`. Replays the call with separate reasoning, if present, and the tool result. Both turns use the same tool settings because templates can render them before the user message. The trailing generation prompt can change, but `cached_tokens` must exceed 80% of the first prompt's token count. The reply's wording is unrestricted. |
| `mtp_multiturn` (`--mtp` / `--draft-model`) | Two consecutive default-adaptive-draft turns verifying non-zero speculative drafting (`timings.draft_n > 0`, valid `draft_n_accepted`), drafter KV cleanup, and zero aborts. |
| `vision_prefix` (`--mmproj`) | Asks one question about a 224×224 PNG that is red, red again, then blue, and continues the blue turn with text. The repeated request must reuse `>80%` of the image turn, the blue image must count fewer cached tokens than it, and the follow-up must reuse `>80%` of the turn it continues. What the model says of the images is not checked. |

Each Phase 1 side is one run of the [benchmark tool](../../scripts/bench/README.md)'s measurement; run the tool
itself to record a build's `512` and `4096` figures with the published protocol.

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
