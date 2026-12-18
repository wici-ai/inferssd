# InferSSD Engineering and Contribution Guide

This file is the single source of truth for contributors, coding agents, and automated PR review in `wici-ai/inferssd`.
It follows a contribution in order: the engineering principles, opening the pull request, the pre-PR self-check, the
review, then the bar the change is judged by and how numerical and performance differences are attributed.
Contributions are accepted under [Apache-2.0](LICENSE) (no CLA or DCO required) and governed by the
[Code of Conduct](.github/CODE_OF_CONDUCT.md). AI-assisted contributions are welcome when you understand, verify,
and take responsibility for the change.

## Engineering principles

1. **Fix bugs at their cause — never patch over symptoms.**
   - Fix invariants in the layer that owns them (scheduler, budget/reclaim, reader, kernel, launcher).
   - **Avoid:** retries, sleeps, downstream clamps, env vars, flags, or silent fallbacks that mask a defect.
   - If a `main` regression cannot be root-caused quickly, revert the offending commit rather than merging a workaround.

2. **Keep logic general and justify every tuning value.**
   - Policy, placement, scheduling, and sizing values (buffers, caches, thread counts, prefetch depths, tile/batch cutoffs)
     must derive from [machine profiles](docs/reference/machine-profile.md), runtime telemetry, model metadata, or hardware capability
     queries.
   - When an empirical constant is genuinely needed, document the physical, architectural, or measured invariant behind it
     and how it behaves across OSes, backends, and models.
   - **Distinction:** hardware/protocol specs and test-fixture constants (page alignment, warp/SIMD width, GGUF/API limits,
     fixed test sizes) are not magic numbers.
   - **Avoid:** machine-name, host-specific, or model-name shortcuts in shared scheduling or placement code.

3. **Extend existing mechanisms; add new ones only for genuinely missing capabilities.**
   - Before coding, trace `main` (`git grep`, `git log`) to find which layer already owns the job (SSD expert execution,
     placement/budget, OS read ring, KV management, draft controller, launcher).
   - **Extend** that owner when the framework already covers the problem (e.g., adding a new MoE architecture or activation
     must extend the shared SSD expert path, not build a model-specific executor or parallel scheduler).
   - **Add a new mechanism** when `main` genuinely lacks the capability and it is necessary (e.g., a new modality such as
     image or video generation). State its boundary in the PR description, and reuse shared lower-level
     infrastructure (memory budget, read ring, engine resources, telemetry, launcher contract).

4. **Prioritize InferSSD's native high-performance path.**
   - InferSSD exists for high-performance native inference: SSD-backed expert streaming, elastic VRAM tiering, measured
     placement, and fused CPU/GPU kernels.
   - New model, quantization, or hardware support must integrate into InferSSD's native path rather than landing via a
     generic low-performance `llama.cpp` catch-all fallback that bypasses SSD/placement optimization.
   - Upstream/resident `llama.cpp` execution serves as a correctness and performance reference (or for workloads that do not
     use SSD experts), not as a default bypass for unsupported SSD MoE paths.

5. **Keep each PR to one independently verifiable concern.**
   - Do not bundle unrelated capabilities, speculative cleanups, or source-layout moves with numerical, algorithmic, or
     performance changes.
   - Split multi-layer or multi-step work (e.g., new kernel -> model integration -> launcher policy) into stacked PRs
     (`base != main`), each independently attributable and passing its own merge bar.

## Pull requests, titles, and licensing

- **Workflow & branches:** Use a short branch name without tool names or internal identifiers (slashes such as
  `fix/...` or `feat/...` are fine). PRs are squash-merged, so the PR title becomes the commit subject on `main` and
  the PR description its body; CI checks both for public-content hygiene. Use the
  [PR template](.github/pull_request_template.md). Document affected memory ownership, thread lifetimes, and
  resource limits.
- **PR titles:** Printable ASCII, `<= 72` characters, format `area: summary` (multiple areas separated by `, `;
  imperative lowercase verb unless starting with an accepted proper noun; no trailing period; no `test` area — use
  the module under test; reverts use `area: revert "summary"`). Checked by
  [scripts/ci/check-pr-title.py](scripts/ci/check-pr-title.py).
  - Allowed areas: `engine`, `ggml`, `cuda`, `metal`, `vulkan`, `cpu`, `server`, `model`, `framework`, `bench`, `ci`,
    `docs`, `build`, `scripts`, `repo`.
- **Public-content hygiene:** Keep internal code names, task numbers, machine hostnames, personal paths, private IPs,
  credentials, private repo links, and AI tool attribution/trailers out of code, branches, commits, PRs, and issues.
- **Repository cleanliness:** Do not add tool-specific or nested AI instruction files or directories (`CLAUDE.md`,
  `.claude/`, `.codex/`, `.cursor/`, `.agents/`, nested `**/AGENTS.md`, etc.); contributor and agent rules live solely
  in this root `AGENTS.md` and `docs/`. Enforced by [scripts/ci/check-layout.py](scripts/ci/check-layout.py).
- **Documentation updates:** Every fact has one home. An update rewrites the sentence, table row, or step that
  owns the fact; it does not append a note beside the old wording or state the fact again in a second place.
  Each document reads as written for the current state.
- **Licensing & attribution:**
  - [LICENSE](LICENSE) (Apache-2.0) and [NOTICE](NOTICE) declare licensing for InferSSD source at the repository root.
    Do **not** add per-file `SPDX-License-Identifier` headers to InferSSD files.
  - Code ported or adapted from `llama.cpp` or any third-party project keeps its original license and any existing
    upstream license/copyright headers untouched, adds a single entry to [NOTICE](NOTICE) if not already listed
    (`llama.cpp` is already listed), and names the source commit in the PR description so the squash commit keeps it.
  - Chat templates copied from a model repository must be listed with source, revision, and license in
    [engine/models/templates/README.md](engine/models/templates/README.md). Bundled `llama.cpp`/`ggml` files keep
    their MIT notices.
- **Upstream `llama.cpp` fixes:** Accepted when they affect InferSSD — demonstrate the InferSSD impact, keep the diff
  minimal, and state whether current upstream has the same bug.

## Pre-PR self-check

Open PRs as **Draft** while iterating. Drafts run the lint, Python, and title checks. Mark the PR **Ready for review**
once the local checks below pass. This starts full Hosted CI and, for collaborators with write access, the
[automated review](#review-workflow-and-responsibility-boundaries).

| Change scope | Required pre-PR verification | Script / Reference |
| --- | --- | --- |
| Every PR | Run one-command preflight (PR title, layout, layering, public scan on committed + uncommitted edits, diff whitespace, fast script unit tests, scope summary) | [scripts/dev/preflight.py](scripts/dev/preflight.py) |
| Python framework / bench | Run full Python CI suite (`ruff`, `ruff format --check`, `mypy`, `pytest`) via `preflight.py --python`; compare frozen cross-platform launches offline first | [scripts/dev/preflight.py](scripts/dev/preflight.py) (`--python`) · [framework/README.md](framework/README.md#development-checks) · [docs/reference/machine-profile.md](docs/reference/machine-profile.md) |
| Adds or changes a test | Place it by what reproducing the behavior needs, as [Where a test goes](docs/development/testing.md#where-a-test-goes) says | [docs/development/testing.md](docs/development/testing.md#where-a-test-goes) |
| Native C++/CUDA/HIP/Vulkan/Metal | Configure/build affected preset (`ggml-cuda` also builds HIP/ROCm) and run `ctest -L ci` under an 8 GiB cgroup scope on Linux with no unexpected skips | [scripts/dev/check-native.py](scripts/dev/check-native.py) · [docs/development/testing.md](docs/development/testing.md) · [docs/development/pr-verification.md](docs/development/pr-verification.md) |
| Runtime, model, server, placement, or perf | Run unified same-device verification via `scripts/dev/verify-local.py` (add `--mtp` or `--mmproj` when touching speculative or vision paths) and paste the Markdown summary it prints into the PR description (see [pr-verification.md](docs/development/pr-verification.md)) | [scripts/dev/verify-local.py](scripts/dev/verify-local.py) · [docs/development/pr-verification.md](docs/development/pr-verification.md) · [docs/benchmarks/methodology.md](docs/benchmarks/methodology.md) |

## Review workflow and responsibility boundaries

- **Automated review (`main` and stacked PRs):**
  - PRs from collaborators with write access enter automated review once marked ready. The first review checks
    the approach and stops if it breaks an engineering principle. Otherwise the reviewer checks the whole diff,
    waits for Hosted CI, and runs any required device checks once nothing else blocks. After approach approval,
    follow-up reviews focus on open findings, new changes, and the checks they affect.
  - **Stacked PRs** are reviewed and verified against their base branch (`base...HEAD`) and approved
    without merging; once the parent PR merges and GitHub retargets the PR to `main`, the reviewer completes final
    verification and merges automatically.
  - **External PRs** (authors without write access) wait for a maintainer to inspect the head commit and trigger the
    automated review workflow.
  - **New commits, edits, and comments:** When you push a new commit, the review in progress stops, and for ready
    PRs from collaborators with write access a review of the new head starts. Editing the title or description
    or adding a comment starts and stops nothing; the reviewer reads the title and description as they are when
    it decides.
- **Answering findings:** Answer each blocking finding with a fix or the requested measurement or reasoning. If you
  dispute a finding or cannot provide the requested evidence, say so explicitly in a PR comment; the reviewer passes
  a dispute to the maintainer. When you answer without a new commit, in the description or a comment, re-request a
  review from `wici-infer`; authors without write access ask the maintainer instead. Removing the code a finding
  concerns answers it only if what remains meets the merge criterion of its kind on its own. Then retitle the PR,
  rewrite its description for what remains, and name what was removed.
- **Clear division of responsibilities:**
  - **PR author owns:** architecture, algorithms, scheduling/placement policy, public API/CLI/schema contracts,
    numerical precision choices, structural `approach` fixes, and design trade-offs.
  - **Automated reviewer owns:** verifying code, CI, and hardware behavior, and — when the approach is approved and
    the PR branch is writable — closing unambiguous, single-root-cause local defects, missing regression tests,
    mechanical hygiene, doc blemishes, and minor local polish directly in one verified commit instead of bouncing the
    PR back or leaving them as notes (never altering design/API choices and never introducing workarounds).
  - **Maintainer owns:** merging clean maintainer-only paths (`.github/workflows/**`, `.github/actions/**`,
    `.github/CODEOWNERS`, root `AGENTS.md`, `.github/CONTRIBUTING.md`, `.github/SECURITY.md`, CI gate scripts,
    `scripts/release/**`, and the installers `scripts/install.sh` and `scripts/install.ps1`), resolving explicit
    author disputes or policy exceptions, handling infrastructure/`main` breakages, and triggering external PR
    reviews.

## What merges and blocking bar

### Merge criteria by change kind

| Kind | Merges when |
| --- | --- |
| New capability (model, backend, multi-GPU, modality) | Existing paths are unchanged, and the new path works on focused fixtures and available target hardware (telemetry confirms the intended path ran) |
| Performance (new mechanism, changed default strategy or launch) | Measured faster on claimed devices/paths and slower on none; no measured gain, no merge |
| Bug fix | Reproduces on `main`, disappears with the fix, and a new regression test fails when only the fix is reverted |
| Documentation, tests, tooling | Text and links are accurate, and changed tests or tools run cleanly |

### Blocking categories (the only reasons a PR is blocked)

1. **`contributing`:** Failing Hosted CI on head, invalid PR title, missing third-party license/`NOTICE` or
   chat-template attribution, public-content hygiene violation, forbidden AI instruction files, an upstream
   `llama.cpp` fix that does not demonstrate InferSSD impact, or a runtime, model, server, placement, or
   performance change whose description lacks the `verify-local.py` summary that
   [Pre-PR self-check](#pre-pr-self-check) requires.
2. **`correctness`:** Reproducible defect on a supported path (wrong output, crash, deadlock, UB, OOB, broken
   contract) or unapproved numerical approximation (models must run as published GGUF defines them unless the model
   architecture or official recipe defines the approximation).
3. **`existing_path`:** Regression on existing models, single-GPU, or default configuration (unattributed divergence
   in reproducible outputs, worse work counters, or unattributed latency regression).
4. **`approach`:** Violation of an [engineering principle](#engineering-principles).
5. **`merge_criterion`:** The change does not meet the [merge criterion](#merge-criteria-by-change-kind) of its kind
   for what its description says it does (for example, a performance change with no measured gain).

### What does not block merge

Never bounce a PR back to the author for these. Leave a brief note for the first two; the third is the automated
reviewer's to fix (see [division of responsibilities](#review-workflow-and-responsibility-boundaries)):
- **Pre-existing `main` limitations:** Gaps that already exist on `main` (always verify `main` first). Do not make
  an unrelated PR pay for pre-existing debt.
- **Unrealistic or unsupported scenarios:** Failures that only occur under artificial fault injection or unsupported
  topologies (e.g., MIG subdevices), or theoretical worst-case margin concerns when real hardware and tests pass.
- **Style preferences and minor local polish:** Naming preferences, minor local repetition inside the PR's own
  mechanism, or small typos/formatting/doc blemishes. Optional refactors outside the PR's scope stay out of the PR.

## Numerical and performance attribution

### Numerical differences

Outputs in the reproducible configuration must match baseline bitwise unless intentionally changed. Attribute every
difference to its exact cause; error magnitude alone never decides:

- **Placement / GPU elastic tier difference that disappears in reproducible config:** Not a defect (live timing and
  free memory vary run to run on GPU expert tiers and the GPU lane); judge on work counters and time.
- **Intentional same-precision kernel change (tiling, fusion, accumulation order):** Prove the first diverging graph
  node is that op, reverting it restores bitwise equality, `test-backend-ops` passes, and it measures faster.
- **Intentional lower precision:** Allowed only if upstream `llama.cpp` computes it the same way on that backend or
  the model's official recipe defines it.
- **Unintended op changed:** Bug — fix before merge.
- **Unknown cause or lost reproducibility:** Stop and escalate to a maintainer.

### Performance and work-counter differences

Never judge a timing or work-counter delta by a fixed percentage threshold alone. Devices experience transient I/O,
thermal, and cache variance, while small genuine regressions can sit inside typical noise bands. Attribute every
notable speedup or slowdown to its cause using correlated counters and per-layer telemetry (`demand_bytes`, `routes`,
`read_bytes`, `read_requests`, `cache_hits`/`misses`, `vram_hits`, `launch_equal`/`launch_diff`, `cold_page_cache`,
and `ssd.place.layer` `wall_us`/`wait_io_us`/`compute_us` split by `prefill` and `decode`):

- **Transient storage or host contention:** `wait_io_us` spikes while `read_bytes`, `read_requests`, `routes`,
  `vram_hits`, and non-I/O compute time (`compute_us`, `ttft - prefill wall_us`) stay unchanged. Attribute to host
  or drive contention and confirm with reversed run order — not a PR regression.
- **Warm-cache or thermal ordering bias:** When `cold_page_cache` is false (macOS/Windows) or drive SLC / GPU thermal
  state drifts across consecutive runs, run both orders (`base -> candidate` and `candidate -> base`). A real speedup
  or regression must hold in both orders rather than inverting when swapped.
- **Launch or placement change (`launch_equal: false`):** Any change in derived strategy or `settings.ssd` (threads,
  VRAM budget, ubatch, prefetch) counts as a performance change; inspect `launch_diff` and attribute the net effect
  across prefill and decode on every affected device.
- **Genuine compute or work shift matching the changed path:** Even a small delta is real when `compute_us`,
  `demand_bytes`, `read_bytes`, `vram_hits`, or `routes` shift consistently with the modified code across devices and
  orders. Conversely, a claimed speedup must match its mechanism (e.g., kernel optimization lowers `compute_us`; I/O
  optimization lowers `read_bytes` or `wait_io_us`) rather than lucky noise.
- **Unexplained slowdown:** A latency regression that persists across run orders and cannot be attributed to noise is
  blocking (`existing_path`) and must be root-caused before merge.
