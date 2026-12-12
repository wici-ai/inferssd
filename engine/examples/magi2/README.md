<!-- SPDX-License-Identifier: Apache-2.0 -->
# MAGI-2 Preview expert streaming (experimental)

This integration runs the routed experts of SandAI's preview transformer from the original BF16 safetensors shards. The adapter looks for each requested expert in GPU memory, then in InferSSD's host expert cache. It reads missing weights from the shard with InferSSD's Linux read ring. The router, expert-parallel dispatch and fused SwiGLU7 kernel come from SandAI. On desktop Blackwell, the preview uses a smaller Triton tile and PyTorch scaled dot-product attention with per-head sink logits. The text encoder, refiner and audio/video decoders come from SandAI.

## Run in the SandAI environment

Use a Linux filesystem with direct I/O, a kernel/container that permits io_uring, the [official MAGI-2 dependencies and checkpoint](https://github.com/SandAI-org/MAGI-2-preview/tree/f68a0f9bbccbea56e0177a9bd912abc3b18ffe61), CMake, and a C++17 compiler. The upstream demo configuration uses eight Hopper GPUs. The single-rank preset below targets 272p preview generation on an RTX 5090. Build the extension with the same Python used by torchrun. The directory variables below refer to separate InferSSD and SandAI source checkouts.

```bash
# From the InferSSD checkout
adapter="$PWD/engine/examples/magi2"
build_dir="$PWD/build-magi2-reader"
cmake -S "$adapter" -B "$build_dir" -DPython3_EXECUTABLE="$(command -v python)" -DCMAKE_BUILD_TYPE=Release
cmake --build "$build_dir" -j2

# From a SandAI checkout at f68a0f9bbccbea56e0177a9bd912abc3b18ffe61
cd /path/to/MAGI-2-preview
git apply --check "$adapter/sandai.patch" && git apply "$adapter/sandai.patch"
export PYTHONPATH="$adapter:$build_dir:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export MAGI2_CKPT_ROOT=/path/to/ckpt
export INFERSSD_MAGI2_BATCH=64
export INFERSSD_MAGI2_CACHE_MIB=auto
export INFERSSD_MAGI2_HOST_CACHE_MIB=auto
export MAGI2_TEXT_ENC_OFFLOAD_MODE=cpu
export MAGI2_PREVIEW_OFFLOAD_MODE=roundtrip
export MAGI2_VAE_OFFLOAD_MODE=roundtrip
MAGI_COMPILE_COMPILE_MODE=NONE MAGI2_DETERMINISTIC=1 NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo \
    torchrun --nnodes=1 --nproc_per_node=1 --master_addr=127.0.0.1 --master_port=29467 \
    inference/pipeline/entry.py \
    --config configs/magi2_preview_one_gpu.json \
    --resolution 272p --seconds 10 --num-inference-steps 4 --seed 42 --deterministic \
    --prompt "a red fox in snow" --output output/ssd
```

`INFERSSD_MAGI2_BATCH` sets the maximum number of active experts staged together **per rank and head**. At checkpoint load, the three expert matrices remain on disk. Each MoE call obtains the routed rows, computes their weighted contributions on the GPU, and reduces all batches in the upstream deterministic scatter order. A larger batch trades more staging memory for fewer kernel launches.

With `INFERSSD_MAGI2_CACHE_MIB=auto`, requests of three or more steps use their first denoising forward pass to measure the workspace on each rank. The adapter budgets the remaining device memory for expert weights, accounting for the process memory limit and reserving an additional 5% of total device memory (at least 1 GiB) for later steps. The second step fills slots on demand. Reuse begins on the third step. The budget is measured again for each request, so different clip dimensions or other GPU allocations change the number of slots.

A numeric `INFERSSD_MAGI2_CACHE_MIB` sets a fixed GPU payload budget in MiB per rank. Unset or zero disables the GPU expert cache. For example, `INFERSSD_MAGI2_CACHE_MIB=9600` allows up to 9.375 GiB of BF16 expert weights in addition to model activations and staging buffers. The adapter assigns GPU slots in layer, head and expert order. Each slot fills on its first use, and later steps reuse it whenever routing selects the same expert in the same layer and head.

`INFERSSD_MAGI2_HOST_CACHE_MIB` defaults to `auto`. InferSSD budgets DRAM using system headroom and the job's finite cgroup v2 memory limit. Run the command inside a cgroup with a memory limit to enable admission. For example, the single-GPU run on a host with 86.4 GiB of RAM used Docker with `--memory=75g --memory-swap=75g`. Without measurable headroom, the reader continues serving misses from disk. A positive number caps host payload in MiB per rank, subject to the same memory checks. Zero disables the host cache. DRAM gives priority to experts from the end of the model so it can serve weights outside the GPU slots. A DRAM hit still transfers the weights to the GPU.

After sampling, each rank reports GPU hits, total requests, host hits, and the number and payload bytes of expert matrix rows read from SSD. Each active expert counts once per head and MoE call, regardless of how many tokens use it. Each expert has three matrix rows, so for a successful request, GPU hits + host hits + SSD matrix rows / 3 equals total expert requests. Payload bytes exclude direct-I/O alignment padding. Both caches release their weights before decoding and on sampling errors.

Set `INFERSSD_MAGI2_REUSE_PACKED=1` to reuse the three CPU output buffers that the reader fills before each transfer to the GPU. This can reduce page faults when streaming from disk or copying from the host cache. The reader retains one batch (about 120 MiB for 64 preview experts) between calls. If an earlier tensor still references a buffer, the next batch gets separate storage. Sampler cleanup releases the reader's buffers. The default is `0`.

Two independent settings control SSD misses. `INFERSSD_MAGI2_REUSE_STAGING=1` keeps the reader's aligned disk buffer between batches until sampler cleanup. Its size is bounded by 32 aligned row slots (about 20 MiB for the preview weights). The default is `0`. `INFERSSD_MAGI2_READ_RUN` limits the number of consecutive missing rows joined in one direct read (1–32, default 1). For example, `4` packs up to four adjacent rows of one matrix per request. Gaps and cache hits split runs. The reader reports `ssd_read_requests`, alignment-inclusive `ssd_requested_bytes` and `retained_staging_bytes` alongside expert payload and hit counts.

The 272p checkpoint uses the `preview`, `text_encoder`, `vae`, `turbo_vae` and `stable-audio-open-1.0` directories (293.24 GB in total). The Linux reader calls `io_uring_setup` and `io_uring_enter`. When using Docker, the container seccomp profile must permit both system calls.

Set `INFERSSD_MAGI2_HEAD_PREFETCH=1` to stream all 256 experts of each nonempty head and run one grouped kernel per head. Rebuild the reader before enabling it. Two slots shared across layers require 960 MiB each of pinned host memory and device memory in total for the preview. The reader fills one slot while the GPU computes the previous head, and a CUDA copy stream transfers the pinned weights. GPU cache budgets are rounded down to complete heads. Reader and hit counts in this mode include unused experts in transferred heads. The default (`0`) retains sparse batches and `INFERSSD_MAGI2_BATCH` sets their size.

The single-GPU command uses the official MagiCompiler eager mode. The full 40-layer preview in the pinned container hit a TorchInductor input-alignment assertion with piecewise compilation. The expert Triton kernels still run on the GPU.

### Optional Cache-DiT for the streamed preview

In the single-rank eager command above, `INFERSSD_MAGI2_CACHE_DIT_THRESHOLD` sets the Cache-DiT residual difference threshold. Zero (the default) disables diffusion caching. To try a four-step run with caching, install `cache-dit==1.5.0` in the SandAI environment and export a positive threshold before running the same command. For example, `0.08` is the library's general default threshold. MAGI-2 output quality and an appropriate threshold for this preset still need evaluation.

The first step runs all 40 layers. On subsequent steps, Cache-DiT runs the two leading dense layers and compares their residual with the previous full computation. A hit reuses the middle 36 layers' residual and skips their attention, expert routing, computation and weight reads. The last two dense layers, audio/video adapters and sampler update still run. The adapter allows at most one consecutive hit and releases cached activations after each request. A hit on a changed input can change the resulting audio and video latents.

The sampling log reports `cached_steps_zero_based` and `skipped_layer_calls`. For a paired comparison use the same seed and prompt, record denoising time and reader payload bytes, and save each run's audio/video latents separately. To exercise the integration on CPU with synthetic layers and real reader I/O, run `MAGI_COMPILE_COMPILE_MODE=NONE python "$adapter/check_cachedit.py"` in the same environment.

On the upstream Hopper setup, unset `INFERSSD_MAGI2_BATCH` to run with SandAI's resident experts. For the eight-rank streamed run, use the official preview config and eight torchrun processes. To compare a complete generation, use identical settings, separate output directories and SandAI's `MAGI2_SAVE_LATENT_PATH` to save each run's latents.

## Focused GPU check

Run this in the same environment after exporting `PYTHONPATH` as above. It compares the streamed output to SandAI's deterministic resident kernel, including sparse routes, padded expert-parallel heads and short file reads.

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 python "$adapter/check.py"
```

In the finite cgroup used for generation, add `--host-cache` to check that a reused expert skips disk reads, mixed batches retain their ordering, and the cache handles changed or truncated shards.

Run `python "$adapter/check_reads.py"` to check direct-read grouping, short reads and buffer reuse without a GPU. With a finite cgroup, add `--host-cache` to cover scatter into mixed hit/miss batches.

## Verified single-GPU preview

On 2026-11-26 a GeForce RTX 5090 ran the official 272p preset using InferSSD commit `3db2f238`, the SandAI revision above, and BF16 checkpoint `2dea51b64db47ee5b4402d36fd90829a0c58913b`. With batch 64, seed 42 and 100 steps, the 10-second text-to-video request completed in 6 h 6 min 14 s after the checkpoint download. Denoising took 6 h 3 min 11 s. The highest whole-GPU reading in 5-second samples was 19,162 MiB on this host.

The resulting MP4 contained 125 H.264 frames at 448×256 and 12.5 fps, with a 44.1 kHz stereo AAC track. Both streams decoded fully. The audio in this sample was very quiet (peak −50.8 dBFS). The 1080p refiner uses a separate attention backend and remains unverified on this configuration.

### Pinned expert blocks, sub-head streaming and Q4_0

With `INFERSSD_MAGI2_HEAD_PREFETCH=1`, set `INFERSSD_MAGI2_PINNED_CACHE=1` to retain immutable expert blocks in page-locked host memory. The first use reads a block into its permanent layout. A later hit uploads its three matrices directly. `INFERSSD_MAGI2_HOST_CACHE_MIB` controls the host budget; each registration checks current system and finite cgroup headroom. Under pressure the reader uses its reusable staging buffers. The GPU caches decoded BF16 weights from the beginning of the model and the host prioritizes blocks from the end. Both release their contents at the end of a sampling request.

`INFERSSD_MAGI2_HEAD_CHUNK` sets the number of consecutive experts in a transfer slot. The default `0` uses the entire head. With `64`, each 256-expert preview head can start computing after its first active 64-expert range arrives. The copy and compute streams share two rotating slots, and all chunks feed the same deterministic scatter. Smaller chunks trade staging memory and latency for additional I/O submissions and kernel launches.

To convert the preview in a separate directory, use an environment with CPU PyTorch, NumPy, safetensors and the dependencies of the repository's gguf Python package.

```bash
PYTHONPATH="$REPO/engine/gguf-py" python "$REPO/engine/examples/magi2/pack_q4.py" \
    /checkpoints/preview /checkpoints-quantized/preview --workers 4
```

Use the new preview directory alongside the original text encoder and VAE in the checkpoint root. The converter preserves each non-expert tensor's bytes. Routed weights use GGML Q4_0 blocks of 32 weights plus a scale, totalling 18 bytes per block. A preview head takes 135 MiB, and all 432 heads take 56.95 GiB for expert payload. Select `INFERSSD_MAGI2_HEAD_PREFETCH=1` when loading this checkpoint. The adapter retains compressed host blocks, transfers packed bytes, then decodes on the GPU before the existing BF16 expert kernel. Quantization changes the weights and can affect generated video and audio. To check the packer, reference decoder, GPU kernel, and pinned cache in a finite cgroup with the patched upstream on `PYTHONPATH`, run `python check.py --transfer --host-cache`.

## Capture and replay a validation request

For a single-rank text-to-video comparison, set
`INFERSSD_MAGI2_CAPTURE_INPUTS=/path/to/new-inputs.safetensors` on the first
run. Run the same request again with `INFERSSD_MAGI2_REPLAY_INPUTS` pointing
to that file and capture unset. Both runs use the normal SandAI entry point.
At the sampler boundary, the fixture preserves the original video noise,
audio noise, and positive and negative text features with their original
shapes and dtypes. Replay checks the timesteps and guidance settings and uses
the saved tensors on the sampling device. A second capture needs a new path.
Record the checkpoint revision, SandAI revision, generation settings and
fixture SHA-256 alongside the result. This fixture compares denoising paths
and bypasses the newly encoded prompt features during replay.

Check the final file independently after generation. This reads both MP4
tracks and decodes every frame with FFmpeg. The default expects a ten-second
448×256 clip with 125 video frames and 441,000 presented samples per stereo
channel. The report counts any final AAC decoder padding separately. Supply
`--seconds`, `--frames`, `--width`, and `--height` for a different profile.

```sh
python "$adapter/verify_media.py" output/ssd/sample_000.mp4
```

Run `python "$adapter/check_replay.py"` for a CPU-only round-trip and
mismatched-input check.
