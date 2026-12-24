# Documentation

[Back to project README](../README.md) · [简体中文 README](README.zh-CN.md)

## Getting started & packaging

- [Quick start](getting-started/quickstart.md): one-command installation and source builds on macOS, Windows, and Linux.
- [Docker](getting-started/docker.md): the Linux CUDA container image and runtime requirements.
- [macOS package](getting-started/macos-package.md): prebuilt Apple Silicon package layout, signing, and releases.
- [Windows package](getting-started/windows-package.md): prebuilt Windows x64 CUDA and Vulkan packages, signing, and releases.
- [Apple Silicon deployment](getting-started/apple-silicon.md): Metal builds, GPU lane, cache, and thread settings.

## Models

- [Supported models](models/compatibility.md): download catalog, SSD expert adapters, native GGUF families, and multimodal input.
- [DeepSeek-V4.1 Engram](models/deepseek-v41-engram.md): Engram table layouts and standalone `--ple` tables.
- [Amazon Ergo](models/ergo.md): Ergo support and where to get its GGUF.

## Runtime reference

- [Framework commands](../framework/README.md): `serve`, `cli`, `profile` and `model-options`, typed settings, and owned launches.
- [Configuration](reference/configuration.md): the typed `inferssd-settings 1` contract.
- [Machine profile](reference/machine-profile.md): what `inferssd profile` measures, caching rules, and speed estimates.
- [Engine resources](reference/engine-resources.md): engine descriptors for installations outside a checkout.
- [Prefix cache](reference/prefix-cache.md): prompt-cache fingerprints, reuse boundaries, and published prefix caches.
- [Runtime telemetry](reference/telemetry.md): the versioned `native-events.jsonl` writer and reader.
- [Usage events](reference/usage-events.md): per-request usage logs recorded for the host.
- [Server log contract](reference/server-log.md): log lines parsed by the desktop app.
- [Models in a file listing](reference/model-options.md): `inferssd model-options`, which groups a folder's or repository's GGUFs into the models a host can add.

## Architecture & internals

- [How it works](architecture/overview.md): expert sources, caches, GPU VRAM tier / GPU lane, batching, and module boundaries.
- [Diffusion SSD prefetch](architecture/diffusion-prefetch.md): direct NVMe block streaming for Diffusion Transformers, coalesced `ReadSpan`s, native `libinferssd_io` read-ring bridge, profile-grounded I/O policy, and `inferssd diffusion` CLI.
- [Native observations](architecture/native-observations.md): per-layer routes, costs, and prefill summaries in native events.
- [Typed reader configuration](architecture/ssd-reader-configuration.md): reader settings, ownership, and test fixtures.
- Architecture decisions: [owned runtime](architecture/adr/0001-owned-runtime.md), [I/O boundaries](architecture/adr/0002-io-boundaries.md) (superseded by [one read ring per OS](architecture/adr/0005-one-read-ring.md)), [resource admission](architecture/adr/0003-resource-admission.md), and [configuration and evidence](architecture/adr/0004-configuration-and-evidence.md).

## Benchmarks

- [Benchmark methodology & historical archives](benchmarks/methodology.md): measurement definitions, reproduction protocol, and archived Oct 2026 4K snapshots.
- [Historical 4K comparison data (Oct 2026)](benchmarks/current-comparison.json): machine-readable data of the archived comparison tables.
- [Benchmark tool](../scripts/bench/README.md), [diffusion benchmarks](../scripts/bench/diffusion/README.md) & [fixed prompts](../scripts/bench/prompts/README.md): measure a machine and model on Linux, macOS or Windows with the `512`/`4K` prompts, plus DiT offload baselines.
- [Real-client traces](../scripts/dev/traces/README.md): the sanitized Claude Code and Codex requests that pre-PR E2E checks replay.

## Development & contributing

- [Engineering and contribution guide](../AGENTS.md): engineering principles, merge bar, numerical/performance attribution, pre-PR scripts, titles, and licensing.
- [Pre-PR verification guide](development/pr-verification.md): one-command preflight, native CI test runner, and same-device inference comparison.
- [Test gates](development/testing.md): where each kind of test goes, and unit, CI, device, and platform test coverage.
- [GPU prefill overhead](development/prefill-overhead.md): placement cost model for batched GPU work.
