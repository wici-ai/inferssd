<!-- SPDX-License-Identifier: Apache-2.0 -->
# InferSSD Engineering and Contribution Guide

This file is the single source of truth for contributors, coding agents, and automated PR review in `wici-ai/inferssd`.
Contributions are accepted under [Apache-2.0](LICENSE) (no CLA or DCO required) and governed by the
[Code of Conduct](.github/CODE_OF_CONDUCT.md). AI-assisted contributions are welcome when you understand, verify,
and take responsibility for the change. Open an issue (using the repository forms) before implementing new
modalities, runtime policies, or broad interface changes.

## Engineering principles

1. **Fix bugs at their cause — never patch over symptoms.**
   - Fix invariants in the layer that owns them (scheduler, budget/reclaim, reader, kernel, launcher).
   - **Avoid:** retries, sleeps, downstream clamps, env vars, flags, or silent fallbacks that mask a defect.
   - If a `main` regression cannot be root-caused quickly, revert the offending commit rather than merging a workaround.

2. **Keep logic general and justify every tuning value.**
   - Policy, placement, scheduling, and sizing values (buffers, caches, thread counts, prefetch depths, tile/batch cutoffs)
     must derive from [machine profiles](docs/machine-profile.md), runtime telemetry, model metadata, or hardware capability
     queries.
   - When an empirical constant is genuinely needed, document the physical, architectural, or measured invariant behind it
     and how it behaves across OSes, backends, and models.
   - **Non-blocking distinction:** hardware/protocol specs and test-fixture constants (page alignment, warp/SIMD width,
     GGUF/API limits, fixed test sizes) are not magic numbers.
   - **Avoid:** machine-name, host-specific, or model-name shortcuts in shared scheduling or placement code.

3. **Extend existing mechanisms; add new ones only for genuinely missing capabilities.**
   - Before coding, trace `main` (`git grep`, `git log`) to find which layer already owns the job (SSD expert execution,
     placement/budget, OS read ring, KV management, draft controller, launcher).
   - **Extend** that owner when the framework already covers the problem (e.g., adding a new MoE architecture or activation
     must extend the shared SSD expert path, not build a model-specific executor or parallel scheduler).
   - **Add a new mechanism** when `main` genuinely lacks the capability and it is necessary (e.g., a new modality such as
     image or video generation). Discuss the boundary in an issue first, and reuse shared lower-level infrastructure
     (memory budget, read ring, engine resources, telemetry, launcher contract).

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

## What merges and blocking bar

### Merge criteria by change kind

| Kind | Merges when |
| --- | --- |
| New capability (model, backend, multi-GPU, modality) | Existing paths are unchanged, and the new path works on focused fixtures and available target hardware (telemetry confirms the intended path ran) |
| Performance (new mechanism, changed default strategy or launch) | Measured faster on claimed devices/paths and slower on none; no measured gain, no merge |
| Bug fix | Reproduces on `main`, disappears with the fix, and a new regression test fails when only the fix is reverted |
| Documentation, tests, tooling | Text and links are accurate, and changed tests or tools run cleanly |

### Blocking categories (the only reasons a PR is blocked)

1. **`contributing`:** Green Hosted CI on head, valid PR title, third-party license/NOTICE and chat-template attribution,
   public-content hygiene, no forbidden AI instruction files, and InferSSD impact shown for `llama.cpp` fixes.
2. **`correctness`:** Reproducible defect (CI, device, test/fixture, or clear unconditional bug on a supported path: wrong
   output, crash, deadlock, UB, OOB, broken contract) or **unapproved numerical approximation** (models must run as
   published GGUF defines them unless the model architecture or official recipe defines the approximation).
3. **`existing_path`:** Regression on existing models, single-GPU, or default configuration (reproducible outputs diverge,
   work counters worsen, or measured latency regresses).
4. **`approach`:** Violates Engineering Principles 1–5 (surface workaround/bypass, unjustified magic tuning, unnecessary
   parallel mechanism beside an existing owner, generic low-perf fallback instead of native path, or bundled unrelated
   mega-PR).

**Non-blocking (note briefly or file a follow-up issue; never block merge):**
- Synthetic fault-injection scenarios not observed on supported hardware, or unsupported topologies (e.g., partitioned MIG
  subdevices).
- Knife-edge theoretical memory margins when real devices and tests pass.
- Pre-existing limitations on `main` (always check `main` first).
- Minor local repetition inside the PR's own mechanism, naming/style preferences, or optional refactors outside scope.

## Numerical correctness and performance attribution

- **Numerical differences:** Outputs in the reproducible config must match `main` bitwise unless intentionally changed.
  Attribute every difference to its exact cause; error magnitude alone decides nothing.
  - *Placement / GPU elastic tier difference that disappears in reproducible config:* not a defect; judge on work counters
    and time.
  - *Intentional same-precision kernel change (tiling, fusion, accumulation order):* prove the first diverging graph node is
    that op, reverting it restores bitwise equality, `test-backend-ops` passes, and it measures faster.
  - *Intentional lower precision:* allowed only if upstream `llama.cpp` computes it the same way on that backend or the
    model's official recipe defines it.
  - *Unintended op changed:* bug — fix before merge. *Unknown cause or lost reproducibility:* stop and escalate to a
    maintainer.
- **Cross-metric performance attribution:** Never judge a timing or work-counter delta by a fixed percentage threshold
  alone. Cross-check correlated counters and per-layer telemetry (`demand_bytes`, `routes`, `read_bytes`, `read_requests`,
  `cache_hits`/`misses`, `vram_hits`, `launch_equal`, `cold_page_cache`, and `ssd.place.layer`
  `wall_us`/`wait_io_us`/`compute_us`). Confirm claimed speedups and unexplained slowdowns with both run orders on the
  same device.

## Pre-PR self-check

Open PRs as **Draft** while iterating; mark **Ready for review** only after local checks and Hosted CI pass so automated
device review runs immediately on a clean head.

| Change scope | Required pre-PR verification | Reference |
| --- | --- | --- |
| Every PR | Run the one-command preflight (PR title, layout, layering, public scan, diff whitespace, scope summary) | [scripts/inferssd/preflight.py](scripts/inferssd/preflight.py) |
| Python framework / bench | Run `pytest`, `ruff`, and `mypy`; compare frozen cross-platform launches offline first | [framework/README.md](framework/README.md#development-checks) · [docs/machine-profile.md](docs/machine-profile.md) |
| Native C++/CUDA/HIP/Vulkan/Metal | Build affected presets (note: `ggml-cuda` also builds HIP/ROCm), run `ctest -L ci` with no unexpected skips, register model-free regression tests via `inferssd_ci_test` | [docs/testing.md](docs/testing.md) · [docs/development/pr-verification.md](docs/development/pr-verification.md) |
| Runtime, model, placement, or perf | Compare base vs. candidate on the same device (reproducible + default configs) using fresh servers and record exact SHA, hardware class, backend, model/quant, and counters | [docs/development/pr-verification.md](docs/development/pr-verification.md) · [docs/benchmark.md](docs/benchmark.md) · [bench/README.md](bench/README.md) · [docs/engine-resources.md](docs/engine-resources.md) |

## Pull requests, titles, and licensing

- **Workflow & branches:** Use a short branch name without tool names or internal identifiers (slashes such as `fix/...` or
  `feat/...` are fine). PRs are squash-merged, so the PR title becomes the commit subject on `main`. Use the
  [PR template](.github/pull_request_template.md). Document affected memory ownership, thread lifetimes, and resource limits.
- **Automated review:** PRs from collaborators with write access are reviewed, verified on devices, and merged automatically
  once ready (stacked PRs with `base != main` wait until retargeted to `main`). External PRs wait for a maintainer to read
  the head commit and trigger review.
- **Upstream `llama.cpp` fixes:** Accepted when they affect InferSSD — demonstrate the InferSSD impact, keep the diff
  minimal, and state whether current upstream has the same bug.
- **Public-content hygiene:** Keep internal code names, task numbers, machine hostnames, personal paths, private IPs,
  credentials, private repo links, and AI tool attribution/trailers out of code, branches, commits, PRs, and issues.
- **Repository cleanliness:** Do not add tool-specific or nested AI instruction files or directories (`CLAUDE.md`,
  `.claude/`, `.codex/`, `.cursor/`, `.agents/`, nested `**/AGENTS.md`, etc.); contributor and agent rules live solely in
  this root `AGENTS.md` and `docs/`.
- **Licensing & attribution:**
  - [LICENSE](LICENSE) (Apache-2.0) and [NOTICE](NOTICE) cover InferSSD source. Omit per-file `SPDX-License-Identifier`
    headers on new InferSSD files added after this guide lands on `main`. Earlier files may carry these headers.
  - Code ported or adapted from `llama.cpp` or any third-party project keeps its original license and any existing
    upstream license/copyright notices, adds a single entry to [NOTICE](NOTICE) if not already listed (`llama.cpp` is
    already listed), and names the source commit in the PR description so the squash commit keeps it.
  - Chat templates copied from a model repository must be listed with source, revision, and license in
    [engine/models/templates/README.md](engine/models/templates/README.md). Bundled `llama.cpp`/`ggml` files keep their
    MIT notices.
- **PR titles:** Printable ASCII, `<= 72` characters, format `area: summary` (multiple areas separated by `, `; imperative
  lowercase verb unless starting with an accepted proper noun; no trailing period; no `test` area — use the module under
  test; reverts use `area: revert "summary"`). Checked by [scripts/check-pr-title.py](scripts/check-pr-title.py).
  - Allowed areas: `engine`, `ggml`, `cuda`, `metal`, `vulkan`, `cpu`, `server`, `model`, `framework`, `bench`, `ci`,
    `docs`, `build`, `scripts`, `repo`.
