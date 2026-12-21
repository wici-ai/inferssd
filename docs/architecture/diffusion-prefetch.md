# Diffusion SSD Weight Prefetch (`inferssd.diffusion`)

InferSSD integrates direct NVMe block/tensor prefetching for Diffusion Transformers (adapted from [`samuelyeung03/ssdiffuse`](https://github.com/samuelyeung03/ssdiffuse), Apache-2.0) on top of InferSSD's native OS direct-I/O and read-ring layer (`libinferssd_io`, ADR 0005), machine storage profiles (`inferssd profile`), and runtime memory budget contracts (`inferssd.strategy.inputs.RuntimeFacts`).

## Architecture overview

1. **Coalesced read-span planning (`plan_direct_spans`):** Parses safetensors headers without loading weights and merges physically adjacent same-file tensor extents into aligned `ReadSpan`s bounded by the active ring submission wave (`CourierConfig.effective_coalesce_max_bytes`).
2. **Strict native OS read-ring path (`DirectReader` + `NativeIOBackend`):** Production reads (`io_backend="native"`, default) route exclusively through `libinferssd_io` (`ssd::platform::open_direct` and `ssd::io::read_ring`: `io_uring` on Linux, IoRing/overlapped on Windows, pool ring on macOS). Discovery, ABI-version, and ring-initialization errors surface immediately rather than falling back to Python `os.preadv`. Explicit `io_backend="python"` is retained strictly as a non-production reference/test baseline.
3. **Profile-grounded I/O policy (`derive_direct_io_config`, `derive_courier_config`):** Derives `alignment_bytes`, `chunk_bytes`, `ring_depth`, and `coalesce_max_bytes` from a `Storage` entry produced by `inferssd profile` (`alignment_bytes`, `random_read`, per-request-size `knee`, and backend `qd_cap` such as profile `qd_cap`, bounded by `pool_ring::max_readers = 32` on macOS) plus workload span geometry. When unprofiled, uses documented fallback invariants (`4 MiB` transfer size matching `inferssd-ssdprobe`'s middle probe point and NVMe `MDTS`, queue depth `4`, and `4096`-byte direct-I/O page alignment).
4. **Host & device staging memory budget (`check_staging_budget`, `Courier`):** Accounts for pinned host ring slots (`num_slots * align_up(slot_bytes + alignment - 1, alignment)`) and CUDA device staging bytes against `RuntimeFacts` (`available_bytes` bounded by any Linux cgroup v2 `memory.max`, caller `memory_budget_bytes`, and visible CUDA free VRAM) before allocating slots.
5. **Dual-mode async staging (`Courier`):** Supports `block` and `tensor_pipeline` lookahead staging on a private CUDA copy stream with zero heavy dependencies (`torch`, `safetensors`) imported at package load time (optional `diffusion` extra).

## CLI usage

```sh
# Inspect OS direct-I/O support, libinferssd_io read-ring backend, and CUDA devices
inferssd diffusion probe

# Measure isolated direct NVMe throughput using the native OS read ring and a machine profile
inferssd diffusion isolated-read /path/to/model.safetensors --profile /path/to/machine.json
```

## Shared Linux cgroup v2 scope contract

`inferssd.platform.resources` exposes `systemd_memory_scope_command` and `inspect_linux_cgroup_scope` (reused by `inferssd.launch.typed` and `Resources.linux`) to construct zero-swap hard-limited `systemd-run` scopes and verify leaf `memory.max`, `memory.swap.max == 0`, `memory.peak` availability, and ancestor `memory.max` / `memory.events` (`oom`, `oom_kill`) counters.

## Matched DiT block-offload benchmark harness

The matched block-offload harness in [`scripts/bench/diffusion/`](../../scripts/bench/diffusion/README.md) compares `inferssd.diffusion.Courier` (`ssd_direct_native` over `libinferssd_io` and the Python reference `ssd_direct_ours --io-backend python`) against third-party offload baselines on the same BF16 DiT block stack inside a verified zero-swap Linux cgroup v2 scope built with `inferssd.platform.resources.systemd_memory_scope_command` and verified with `inspect_linux_cgroup_scope`.

For checkpoint-free validation, pass `--geometry medium --synthetic-blocks N` to generate a deterministic BF16 safetensors checkpoint on disk, and `--profile /path/to/machine.json` to ground chunk size and ring depth. Aggregate results with `python3 -m scripts.bench.diffusion.summarize_stage1 <results-dir>`.
