# Matched SSD prefetch baselines for Diffusion Transformers

Adapted from [ssdiffuse](https://github.com/samuelyeung03/ssdiffuse) (Copyright 2026 Samuel Man Hin Yeung, Apache-2.0) and integrated with `inferssd.diffusion` and the native `libinferssd_io` direct-I/O read ring.

Run the harness from the repository root on Linux. CUDA runs need native BF16 support, PyTorch with fused SDPA support for your GPU, and `safetensors`. Install the relevant optional packages for `diffusers` or `mmgp` baselines.

```bash
python -m pip install -e "framework[diffusion]"
python -m scripts.bench.diffusion.matched_block_bench --help

# CPU / schema dry run (no GPU or checkpoint needed)
python -m scripts.bench.diffusion.matched_block_bench --dry-run --backend ssd_direct_ours \
    --prefetch-depth 2 --sdpa-backend cudnn --output-dir results/smoke

# Synthetic BF16 CUDA run (no external 61.73 GiB checkpoint needed)
python -m scripts.bench.diffusion.matched_block_bench --backend ssd_direct_ours \
    --geometry medium --synthetic-blocks 8 --steps 4 --io-backend python \
    --output-dir results/synthetic-python
python -m scripts.bench.diffusion.matched_block_bench --backend ssd_direct_native \
    --geometry medium --synthetic-blocks 8 --steps 4 \
    --native-lib build-ssd/bin/libinferssd_io.so \
    --output-dir results/synthetic-native

# Full H3 checkpoint comparison under an 11 GiB cgroup v2 cap
export SSDIFFUSE_CHECKPOINT=/path/to/original-bf16/FL2VA/transformer
python -m scripts.bench.diffusion.matched_block_bench --backend ssd_direct_ours --io-backend python --workers 1 --output-dir results/direct-w1
python -m scripts.bench.diffusion.matched_block_bench --backend ssd_direct_native --workers 1 --output-dir results/direct-native
python -m scripts.bench.diffusion.matched_block_bench --backend ssd_direct_staged --workers 1 --output-dir results/direct-staged
python -m scripts.bench.diffusion.matched_block_bench --backend pagecache_mmap --output-dir results/pagecache
python -m scripts.bench.diffusion.matched_block_bench --backend diffsynth_disk --output-dir results/diffsynth
python -m scripts.bench.diffusion.matched_block_bench --backend lightx2v_disk --output-dir results/lightx2v
python -m scripts.bench.diffusion.matched_block_bench --backend diffusers_disk \
    --offload-to-disk-path results/diffusers-groups --output-dir results/diffusers-disk
python -m scripts.bench.diffusion.matched_block_bench --backend diffusers_cpu --output-dir results/diffusers-cpu
python -m scripts.bench.diffusion.matched_block_bench --backend mmgp --mmgp-profile 5 --output-dir results/mmgp5
python -m scripts.bench.diffusion.summarize_stage1 results
```

Each non-dry-run execution uses a fresh output directory and a dedicated user scope with `MemoryMax=11G` and `MemorySwapMax=0` via `systemd-run --user --scope`. The worker verifies the kernel limits before launching the benchmark. Use `--allow-existing-scope` inside an already-limited cgroup, or `--no-cgroup` to run without a cgroup wrapper (`limits_verified=false`).

For an arbitrary command, invoke the telemetry wrapper directly:

```bash
python -m scripts.bench.diffusion.cgroup_telemetry --output-dir results/custom -- python3 my_benchmark.py
```

## Backends

| Backend | Weight path |
| --- | --- |
| `ssd_direct_ours` | `inferssd.diffusion.Courier` with coalesced `ReadSpan` direct I/O, pinned host ring slots, preallocated GPU weight slots, and dual CUDA event fencing. Uses `--io-backend native` by default with optional `--native-lib`. Pass `--io-backend python` for the Python reference. |
| `ssd_direct_native` | Same `inferssd.diffusion.Courier` pipeline with `io_backend="native"` forced, using `libinferssd_io` (`io_uring` on Linux, `IoRing` on Windows, thread-pool ring on macOS). |
| `ssd_direct_staged` | Original standalone `StagedLoader` with aligned `os.preadv` `O_DIRECT` spans and event-ordered async H2D. |
| `pagecache_mmap` | Raw file-backed mmap into pinned slots with a CUDA transfer stream. |
| `lightx2v_disk` | LightX2V block-mode lazy offload manager when importable, or matched safetensors slot replica. |
| `diffsynth_disk` | DiffSynth `DiskMap` when importable, or shard-backed `safetensors.safe_open`. |
| `diffusers_disk` | Diffusers `apply_group_offloading` with `offload_to_disk_path`. |
| `diffusers_cpu` | Diffusers `apply_group_offloading` with pinned CPU backing. |
| `mmgp` | Installed `mmgp.offload.profile` (profile 5 default or 4 on request, BF16). |

## Geometries

| Preset | Blocks | Hidden | Heads × Head Dim | FFN | Tokens | Block Payload |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| `tiny` | 2 | 16 | 2 × 8 | 32 | 12 | 10,400 B |
| `medium` | 12 | 2,048 | 16 × 128 | 5,632 | 4,096 | ~170 MiB |
| `h3` | 50 | 5,376 | 56 × 128 | 14,336 | 32,640 | 1,291,143,680 B (60.12 GiB total) |

Use `--synthetic-blocks N` with `--geometry tiny|medium|h3` to generate a deterministic, numerically finite BF16 safetensors checkpoint under `<output-dir>/synthetic_checkpoint` and run real CUDA DiT benchmarks without external weights.

See [Diffusion SSD Weight Prefetch](../../../docs/architecture/diffusion-prefetch.md) for the architecture and cgroup requirements.
