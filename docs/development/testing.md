# Test gates

## Where a test goes

Place each test where you can reproduce the behavior it checks. The table gives every behavior one place, so it
is checked there and not again in another row: a second copy adds run time and no coverage. The table also shows when
a test runs during the author's [pre-PR self-check](../../AGENTS.md#pre-pr-self-check), the
[automated review](../../AGENTS.md#review-workflow-and-responsibility-boundaries) with Hosted CI, and the release
check. The release check runs the candidate commit on each device and model listed together on the release page.

| Reproducing the behavior needs | Write | Pre-PR self-check | Automated review | Release check |
| --- | --- | --- | --- | --- |
| Engine code and what a hosted runner offers (CPU, files, a memory limit), with no downloaded model or external network access | A native test in [engine/tests](../../engine/tests), registered with `inferssd_ci_test` | `check-native.py` | [Hosted CI](#hosted-ci) when native jobs run, on each OS that registers the test | Not run |
| A GPU or other hardware a hosted runner lacks, with no downloaded model | A native test executable kept out of CTest so it never takes a shared device on its own | The author runs it on an owned device and names the test in the PR description | The reviewer can run it on a matching device | Not run |
| A real model on a real device to compare outputs, routes, launch settings and speed against the base | No new test. Use the existing comparison requests. | [verify-local.py](../../scripts/dev/verify-local.py) Phase 1, base against candidate | Base against the pull request on the devices selected for the change | The commit's reproducible and default runs and the benchmark figures |
| A real model on a real device, for a client workflow that no fixture reproduces | A scenario of the [end-to-end suite](pr-verification.md) in `verify-local.py` | `verify-local.py` Phase 2 | Not run | The suite |
| Python code | A Python test in [framework/tests](../../framework/tests) for `framework/` or [scripts/tests](../../scripts/tests) for `scripts/` | [preflight.py](../../scripts/dev/preflight.py) with `--python` for the framework. Add new script test files to `SCRIPT_TESTS`. | The Python jobs discover framework tests with pytest. List new script test files in the [lint job](../../.github/workflows/ci.yml) too. | Not run |

- A GGUF that the test writes itself, or a vocabulary bundled under [engine/models](../../engine/models), is not a
  downloaded model. Server, slot and chat behavior built on one belongs in the first row: `test-server-anthropic-stream`
  writes a one-layer model with a 128-token context to check that the slot serves a request after context-limit errors.
- Test at the layer that owns the behavior. Build the state it acts on directly (a task result, a queue, a cache
  entry) instead of reaching it through HTTP, a race between threads or a sleep, so the case gives the same result on
  every run.
- A hosted runner stalls and shares its CPUs, so a time measured there must not decide a result. The SSD executor's
  fixtures place by the start costs (`place_costs`) and by the idle windows a case gives (`lookahead_windows_us`)
  instead of the clock. Set `live_costs=1` only in a case about the learning itself, and assert nothing that a stall
  could change.
- The memory a hosted runner has free moves with everything else on it, so it must not decide a result either. The SSD
  executor's fixtures run on a machine of their own (`host_machine_room`, 8 GiB) whose memory only the test's process
  uses, the same on every OS. A context gets one from `host_fixture` in `test-kv-dynamic-q8.cpp`. Set
  `host_machine_room=0` only in a case about reading the real machine or its cgroup.
- Add a case to the existing test executable for the code it covers. Start a new executable only for code that no test
  covers yet. Each extra target adds a link step on every platform that builds it.
- A model run does not replace the [regression test for a behavior fix](pr-verification.md#evidence-by-kind-of-change).
  Put that test in the first row that reproduces the defect. Keep checks for individual bugs out of the requests
  used to compare two builds.
- An end-to-end scenario is there to expose engine problems that only a run with a real model shows, so it leaves
  to native tests what they check without one. The release check runs the core scenarios on every model. Optional
  scenarios such as vision require the corresponding inputs. Check what the engine does as strictly as the client
  workflow allows: what the parser makes of the model's output, token accounting, cache reuse. What a model is able
  to say must not decide a result, so do not assert the wording of an answer. A check that fails is a finding to
  examine. Do not loosen it until it passes.
- Register each test executable with CTest or document how to run it in a comment beside its target in
  [engine/tests/CMakeLists.txt](../../engine/tests/CMakeLists.txt).
- The Python HTTP suite under `engine/tools/server/tests` comes with `llama.cpp` and downloads its models, so no gate
  runs it. InferSSD server tests go in the first row.

## Hosted CI

Hosted CI runs the native tests labelled `ci`. On Linux, macOS and Windows it builds the target
`inferssd-ci-tests` and runs `ctest -L ci`, which selects the `ci` tests that OS registers. On Linux the
tests run in a systemd scope with an 8 GiB memory limit, the finite cgroup v2 limit that `ssd_cpu_sink_cache_load`
reads. A test joins by calling `inferssd_ci_test(<executable target> <test>...)` next to its
`add_test` in [engine/tests/CMakeLists.txt](../../engine/tests/CMakeLists.txt). The full suite selects tests by label.
A missing executable, a skipped test or zero selected tests fails the job.

On Linux and Windows, the reusable build workflow (`ci-native-build.yml` on `main`) compiles `inferssd-ci-tests`
once, exports a portable manifest (`scripts/ci/run-ci-manifest.py`), and distributes the binaries across
8 independent test shards. On macOS, 4 parallel shards each build only the CMake test targets assigned to
that shard (plus CLI/smoke targets on the final shard). Within each shard, portable tests and the allowlisted
pure-compute CPU sink cases run in parallel, while `RUN_SERIAL`, memory-envelope/`device` cases, and (on
macOS) GPU-initializing binaries run serially. A lightweight `changes` job checks whether any native engine,
CMake, or native CI files changed; non-native pull requests and merges (such as docs-only or Python-only
changes) skip the native build and shard jobs while the required `cpu-unit` aggregate gate still completes
cleanly. The required `cpu-unit` check aggregates `changes`, `linux-build`, and all Linux shards; the required
`python` check aggregates Python 3.9, 3.12, and 3.14.

Same-repository pull requests, pushes to `main`, and manual runs can use dedicated warm builders configured
via repository Actions variables (`INFERSSD_LINUX_CI_BUILD_RUNNER`, `INFERSSD_LINUX_BUILD_RUNNER`,
`INFERSSD_WINDOWS_CI_BUILD_RUNNER`, `INFERSSD_WINDOWS_PR_RUNNER`, `INFERSSD_WINDOWS_BUILD_RUNNER`,
`INFERSSD_WINDOWS_CUDA_BUILD_RUNNER`, and non-PR `INFERSSD_MACOS_BUILD_RUNNER`), retaining compatible CMake
and Ninja outputs in the runner tool cache keyed by CMake inputs, toolchain identity, and configure flags.
Test shards and fork pull requests default to standard public hosted runners (`ubuntu-24.04`, `macos-15`,
`windows-2025`), with optional `INFERSSD_*_CI_RUNNER` / `*_HEAVY_TEST_RUNNER` / `INFERSSD_WINDOWS_SSD_RUNNER`
overrides when set. Native builds use `sccache`, supporting an optional GCS bucket
(`SCCACHE_GCS_BUCKET` / `INFERSSD_SCCACHE_GCS_BUCKET`) on self-hosted runners and Actions cache on hosted
runners.

The **CI toolchain images** workflow checks the CUDA 13.0, CUDA 13.4, ROCm 7.2, and Linux Vulkan build
environments. A run from `main` publishes the images to GHCR and records their digests in the job summaries. Set
`INFERSSD_CUDA_130_CI_IMAGE`, `INFERSSD_CUDA_134_CI_IMAGE`, `INFERSSD_ROCM_CI_IMAGE`, and
`INFERSSD_VULKAN_CI_IMAGE` to those GHCR digest references to use preinstalled build dependencies; when unset,
the jobs fall back to the pinned upstream images and install the same packages during CI.

Besides the tests that [need unavailable hardware, a downloaded model or external network access](#where-a-test-goes),
`ci` leaves out the store fixtures under `engine/tests/ssd/fixtures/c0-store` that link the test-only legacy runtime.
The bundled llama.cpp tests selected for InferSSD coverage include `test-reasoning-budget`, `test-jinja`,
`test-chat-auto-parser`, `test-grammar-parser`, `test-grammar-integration` and the `test-kv-cache-grow-*` cases.
The full `test-chat` suite runs on Linux and macOS and checks bundled templates against the Claude Code and
Codex CLI traces. Windows shared builds omit this target.

CMake documents platform restrictions next to the tests. For example, `graph_lane` counts only on macOS,
the one runner with a GPU for the lane. The `test-kv-cache-grow-*`, `ssd_cpu_sink_cache_load` and
`ssd_cpu_sink_work_reclaim` cases do not count on macOS.

The `unit` CTest label contains only model-free tests that require neither a GPU
nor cgroup setup. Build the targets before running `ctest -L unit`; a missing
executable, skipped test or zero selected tests is not a passing gate. The CUDA workflow (`cuda.yml` → `accelerator-build.yml`) compiles the
server across CUDA 13.0/13.4 (`sm_120a` and `sm_121a`), Linux ROCm (`gfx1201`),
Linux Vulkan (`linux-vulkan`), and `windows-cuda` on `main` and on pull requests
that change the engine or build configuration; it does not establish GPU runtime
correctness.
Device runs must record both the selected and actually executed tests.

The generic SSD tests use `test-ssd-*` for source files and executables, and
`ssd_*` or the executable name for CTest. The SSD runtime's symbols, log prefixes
(such as `[ssd_cpu_sink_cache]`) and CMake option (`GGML_CUDA_SSD_VRAM_TIER`) use
`ssd` as well. The former `kimi` names came from the predecessor repository, whose
runtime was first written for a Kimi model. Kimi model support and
`test-kimi-deepseek2-guards` keep their model-specific names. Frozen
oracles, the recorded c0-store references and release-comparison sources retain
their original names, paths and hashes, and the retired `GGML_KIMI_*` environment
variables keep their names where the engine and the launcher refuse them.

The CPU sink suite runs on Linux, macOS and Windows against the same ggml
reference graphs, bit for bit. It exercises direct reads, the OS read ring
(io_uring on Linux, IoRing on Windows), affinity, the host memory envelope and
experimental scheduling paths; on Linux also cgroup memory limits. It is not
interchangeable with the portable unit gate. Do not interpret a full-suite run on a small hosted runner as
a production device acceptance test. GPU suites need dedicated launchers
and explicit resource prerequisites before they can become automated gates.

Some bundled upstream tests in a full run depend on outside resources: `test-download-model`
fetches the model that `test-thread-safety` and `test-state-restore-fragmented` use,
`test-tokenizers-ggml-vocabs` clones vocabularies with Git LFS, `test-quant-type-selection`
compares its recorded snapshots with the current Hugging Face files, and `test-jinja-py`
needs `python3` with `jinja2`; exclude them with `ctest -E` where these are unavailable or have changed.

## Vulkan runtime power management

On Linux a discrete GPU whose PCI device has `power/control` set to `auto` (amdgpu's default for a GPU that
drives no display) suspends after a few idle seconds, and the kernel first moves its VRAM contents to host
memory. The Vulkan backend keeps such a GPU awake while it uses it. `test-vulkan-keep-awake` holds a buffer in
VRAM, stays idle for twice the autosuspend delay and fails if the GPU suspended. Run it on an owned GPU that
nothing else uses; it skips where runtime power management does not suspend the GPU.

## Q2_0 support

`test-q2_0` checks the upstream type-42 group-64 layout (18 bytes per block),
all packed byte values, independent decoded dot products, 640-column rows and
invalid scales. It runs in hosted CI. The `ssd_cpu_sink_swiglu_q2` and
`ssd_cpu_sink_swiglu_q2_ordinary` tests include mixed
IQ3_XXS up/gate and Q2_0 down experts at 2560/640 geometry, compared bit for bit
with a resident ggml graph for decode and grouped prefill. `ssd_source_index`
checks the corresponding unaligned 180-byte expert aliases and direct reads, and
a two-shard GGUF whose experts it indexes from the headers and reads back.

CUDA supports Q2_0 conversion, row gathering, matrix-vector and matrix-matrix
products, including the SSD expert tier. On an owned GPU, run
`test-ssd-vram-mm`, `test-ssd-vram-generic` and `test-ssd-vram-group`.
These check literal packed codes (including the fourth level), GPU products
against CPU and independent reference products, mixed IQ3_XXS/Q2_0 experts
at 2560/640 geometry, resident cache hits, grouped prefill and layer format
changes. Rows of 640 values use GPU matrix-vector or dequantization plus
cuBLAS products because they do not fill the integer matrix kernel's tile.
`test-backend-ops test -b CUDA0 -p q2_0` checks the standard backend operations.

Synthetic tests do not establish full-model generation correctness: run a model
with Q2_0 experts at the normal VRAM budget and check GPU expert activity and
long-prompt prefill; `--set vram.budget=0` keeps every expert on the CPU for
comparison.

## Shared expert store

`LLAMA_SSD_STORE` is on by default on Linux, macOS and Windows. The store is a
static library that only llama links; each context owns its source index. The
supported configuration uses bundled ggml, shared or static libraries, the CPU
backend, and linked backends (`GGML_BACKEND_DL=OFF`, `GGML_CPU_ALL_VARIANTS=OFF`).
The GPU SSD build (`GGML_CUDA_SSD_VRAM_TIER=ON`, set by the `linux-cuda`,
`linux-rocm`, and `windows-cuda` presets) needs no liburing either: on Linux the read ring submits io_uring
requests through system calls. System-ggml and runtime backend-plugin variants remain
outside this store's supported build boundary. Every OS runs configured experts
through the store and the CPU sink. The OFF configuration is retained for explicit legacy
comparison, not as a runtime fallback. `ssd_source_index` checks the store end to
end on every OS.

The legacy store fixtures below are Linux-only. `test-c0-store` and `test-c0-config` link the actual production store target and
compare it with a fixed test reference. `test-c0-parser-failures` injects
allocation and callback failures into the parser to verify handle cleanup.
Their CTest names `c0-store`, `c0-config` and `c0-parser-failures` carry `unit`
and `ci`. The cross-DSO/mock-provider, source-open-hook and direct
I/O fixtures carry `device`; they do not silently join the hosted unit gate.
The production store CMake target does not read the fixture's reference includes
or execute Python. The fixed reference is copied only in the test configuration.

Successful shared initialization emits one receipt:
`[ssd_store] provider=cuda|portable sources=N entries=N published=1`.
Together with loaded-library hashes and direct-file descriptor identity, this
records which provider populated the single owner. It is not a replacement for
the finite-RAM same-sink numerical comparison or normal reader-shutdown checks.

## CUDA handle allocation recovery

On Linux shared CUDA builds, `test-ssd-cublas-retry` links the backend's real
cuBLAS creation/reclaim helper and interposes `cublasCreate_v2` only inside the
test executable. Eight deterministic cases cover success, repeated allocation
failure followed by recovery, absent/busy/deferred reclaimers, zero progress,
callback failure and non-allocation errors. Failed creates never publish a handle.
The fixture does not exhaust device memory; it still selects a CUDA device, so
run it explicitly on an owned GPU alongside `test-ssd-vram-group` and
`test-ssd-vram-elastic`:

```sh
cmake --build build-linux-cuda --target test-ssd-cublas-retry
build-linux-cuda/bin/test-ssd-cublas-retry
```

On an NVIDIA GPU (device 0), the shared-library fixture below checks when a real
graph first creates its cuBLAS handle. It covers a custom matvec, a failed
reservation with no reclaim progress, a successful retry and handle reuse.

```sh
cmake --build build-linux-cuda --target test-ssd-cublas-reserve
build-linux-cuda/bin/test-ssd-cublas-reserve
```

## Device failures

Device failures are not allowlisted. Record each one with its full test name,
reproduction conditions and outcome on the current hardware. A test with a
hardware-specific numeric expectation must document that expectation rather
than become a generic skip.

## Resource prerequisites

The registered sink/prefill I/O fixtures carry `device`; cache-admission cases
additionally carry `cgroup` on Linux and `envelope` on macOS and Windows, where
the native host ledger always has one. The metadata-only prefill graph and cache
compute-policy tests carry `unit`. Modes that need a Linux facility (cgroup v2
limits, `/proc`, forked `RLIMIT_MEMLOCK` children, pread interposition) return
77 elsewhere; a registered case with such a part prints `status=SKIP` for that
part and runs the rest. Existing manual CUDA workloads remain manual; adding
labels does not authorize a device run.

A fixture returns 77 with a reason for insufficient CPU affinity (compute and I/O
participants are reported separately), unavailable io_uring setup, unsupported
aligned direct reads on its actual input filesystem, or a missing required finite
cgroup on Linux. An unreadable native envelope on macOS or Windows is a failure.
The finite-cgroup probe does not infer a payload budget: fixtures may change
reserves or intentionally exercise pressure. Their explicit size and owned-scope
rules remain authoritative, including the load-room minimum check. Use the
intended storage directory through `TMPDIR` (`TMP` on Windows); probing another
mount does not establish that this fixture's filesystem supports direct I/O.

Fixed-buffer tests use the actual `IORING_REGISTER_BUFFERS` result, including the
real ring geometry and concurrently live rings. EPERM or ENOMEM there records a
skip and the current `RLIMIT_MEMLOCK`; a tiny successful registration is not
proof of the full pin budget. Negative memlock tests still deliberately lower
the child limit and assert rejection. Malformed settings, missing files, short
reads, ordinary allocation errors, registration EINVAL/EFAULT, and numerical
mismatches remain failures. No runtime fallback is added.

CTest preserves 77 as skipped in JUnit. The device gate compares every status with
an explicit reviewed baseline and rejects an all-skipped selection. ASan cannot
establish the prefill cache's process-RSS release assertion: that lifecycle test
executes its other assertions but returns 77, requiring a separate normal-build
pass for physical-release acceptance. Device allowlists and hosted runner
capabilities must be measured on the current hardware, not inferred from
historical failure totals; none is recorded in this repository yet.

## Apple Silicon integration

macOS runs configured experts on the same CPU sink and store as Linux and
Windows, so the sink, prefill, store, read-ring and platform suites above are its
expert-path tests. `test-llama-mmap-dontneed` separately verifies Apple's mapping
advice with a tiny temporary file; production memory/performance effects still
require model runs.

The Mac CI build enables Metal and runs a hosted-runner subset of those suites:
the sink at one to three ggml threads, its SITU, SWIGLU_CLAMP and SWIGLU activations,
Muse Spark's experts with their post norm and grouped prefill, bit for bit against
ggml reference graphs, the prefill llama graph, and the store's source index, read ring and platform layer. It also
exercises Muse rendering with `test-chat --template muse-spark` and checks the
Q4_K/Q5_K/Q8_0 CPU `MUL_MAT_ID` cases. This is a compilation and synthetic
correctness gate. The separate target-device gate still needs matched model token
sequences and memory/performance measurements; no model result follows from
hosted CI.

## Windows

On Windows, CI runs `windows-framework` for the Python framework tests and a
separate `windows-build` + sharded `windows` matrix that builds the engine as
`install.ps1` does (LLVM clang with the Visual Studio C++ tools' environment,
without a GPU backend) and runs the synthetic and platform tests of the Linux
job that Windows builds, the sink and grouped prefill tests of the Mac job, and
the Windows host budget, platform file and both read ring backends. A test that
builds llama's internal classes stays off Windows, because `llama.dll` does not
export them. Like the other hosted jobs, it is a compilation and synthetic
correctness gate.

The CUDA workflow also builds `windows-cuda` (LLVM clang for the C++, `nvcc` with
the Visual Studio host compiler) from NVIDIA's redistributable toolkit archives.
It compiles and links only; no GPU runs it.
