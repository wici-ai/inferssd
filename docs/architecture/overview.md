# How it works

[Back to README](../../README.md)

The model router chooses the experts needed by each token. InferSSD manages how those expert weights are indexed, read from SSD, cached and executed.

```mermaid
flowchart LR
    S[GGUF or matching expert pack on SSD] --> I[Expert source index]
    M[Model router] --> E[Selected experts]
    I --> R[RAM expert cache]
    E --> R
    R --> C[CPU expert compute]
    R --> G[CUDA, ROCm or discrete Vulkan expert VRAM tier]
    R --> L[GPU lane: unified-memory Vulkan or Metal]
    C --> O[Model output]
    G --> O
    L --> O
    D[Dense compute: Metal, CUDA, ROCm or Vulkan] --> O
```

## Expert sources and caching

Source indexes locate expert byte ranges in the model's GGUF files, a matching v1 expert pack, or an alias index of other files. The engine indexes GGUF files from their headers with ggml's own reader, without copying the payload. The framework reads no GGUF file: before a launch it asks the server for the model's facts (`inferssd-server --ssd-model-facts MODEL`), which the engine builds by the steps of its load, the routed experts' layout among them, without reading a weight or starting a backend. Packs group expert slices by layer and expert with **4 KiB alignment**, preserving the existing quantized bytes. The v1 format has no checkpoint fingerprint, so keep each pack paired with its source checkpoint.

The runtime owns immutable source metadata, readers, host-budget accounting and telemetry for each context. Executors borrow those services. Linux, macOS and Windows run configured experts on the same CPU sink, which reads through the OS read ring (`io_uring` on Linux, IoRing on Windows when supported, or overlapped `ReadFile` when IoRing cannot be initialized, persistent reader threads with `F_NOCACHE` on macOS) into its RAM cache. CUDA, ROCm and discrete Vulkan can add a resident GPU VRAM cache tier. On Metal, the GPU computes decode's experts [in the RAM cache](#decode-in-the-ram-cache), and on Metal and unified-memory Vulkan the sink can share routed expert work with [the GPU lane](#the-gpu-lane). Device and source validation remains necessary for the selected configuration.

## Decode in the RAM cache

Metal reads host memory where it is, so it computes decode's experts in the RAM cache itself, without a copy in GPU memory, when measured placement costs favor mapped execution over the overlapping CPU-sink path. As a mapped token begins, the sink makes each active layer's enabled slots one range with all its pages in, and the GPU maps that range. A layer's node on the CPU then only looks up the experts its tokens selected, reads those missing into slots, and gives each one's slot number; the graph computes them like a layer the GPU holds, with `GGML_OP_MUL_MAT_ID` over the slots instead of the experts. A slot holds an expert's matrices at the same places for the whole layer, whatever their offsets in the file (aligned in reader threads for preload, prefill, lookahead, and mapped decode, while CPU-sink decode skips decode-time shifts and tracks per-slot alignment).

Because mapped decode waits for all missing reads of a layer before the GPU runs its projections, miss-heavy I/O-bound layers where reads already hide most CPU compute stay on the CPU path. When the RAM cache already holds resident pages and its enabled slots cannot hold every deferred expert (so capacity misses can occur), the sink measures the first decode token on the CPU path before settling or wiring Metal buffers; miss-heavy workloads stay on CPU without wiring, while cache-friendly workloads (or sessions whose cache warms up later) wire asynchronously while a token runs on CPU. When placement keeps every active decode layer on the CPU path, device mappings are released, per-token settling is skipped, and the cache reclaims any headroom held back for mapped resizing.

The mappings last from token to token and across prompts. A layer is mapped again when its slots change, so while slots are mapped the cache changes its size in steps, and takes more slots only once decode has run ten times as long as the last mapping took. After a prompt that took the mappings, the first mapped token runs on the CPU path while new ones are made. They count in the GPU's working set, of which a sixteenth stays free for the other processes: layers beyond that stay on the CPU path. A prompt that needs the cache's room, or whose graph needs the GPU's, has the GPU let go of every mapping first. Layers whose experts need more than a slot's three matrices (a merged gate and up with a bias, GroveMoE's second experts), LoRA adapters and `vram.budget = 0` stay on the CPU path.

## The GPU lane

A GPU that shares host memory and has no resident VRAM tier takes the heavy experts of a prompt pass through the graph lane (`engine/ggml/src/ggml-ssd/gpu/graph-lane.cpp`), on unified-memory Vulkan and Metal alike. The lane is written over the ordinary ggml backend interface: it reads the weights in place from the read ring, runs up, gate, the activation and down as one graph over the experts whose reads have landed, and adds the rows into the pass's output. An expert with many tokens costs the GPU far less than the CPU: one matrix is read once for all its rows.

The sink uses measured costs to choose which experts run on the GPU. The lane has no resident expert cache across layers. During decode, it can also run batches of experts from host memory on integrated Vulkan devices that support host imports or host-accessible buffers, and on Metal for the layers the CPU path computes. A pass limited by the drive moves little because reads already hide most of the compute time.

The first successful graph containing a new weight-format pair, geometry, activation kind or exact expert row count stays out of the steady cost fit. Its execution time and expert/route counts remain in the request's measurements; later graphs of warmed shapes supply fit observations.

`vram.budget = 0` keeps every expert on the CPU. A pass whose working memory the host budget refuses stays on the CPU by itself. The lane supplies F32 input tensors to ggml, but quantized weight kernels may quantize the input and hidden activations internally for integer dot products. CPU and lane rows can differ with the backend's precision, and the plan depends on measured times, so a reply can differ between runs where the lane is in use.

## Threads

CPU compute runs on one pool, ggml's threadpool, for dense and expert work alike. A sink node is an ordinary multi-threaded ggml op: every CPU-backend thread of the graph enters it, thread 0 opens a call for the node's thread count and runs the layer, and the other threads join the call as its compute participants until it closes. Each compute phase splits its rows over the participants, by atomic row chunks or explicit row weights; a decode phase uses all of them, or the first `cpu.decode_participants`. A call closes only once every thread of the node has joined it and ggml's barrier after the node waits for each one, so the launch sizes the decode pool to the fewest threads that stream the experts' weights at the best measured rate: past that, memory bandwidth adds nothing and each thread only adds a wait. Between decode tokens the sink also measures the busy time of the CPUs the process may run on that the graph's threads did not take (the GPU backend's threads, the reads, other processes): a decode graph then runs on the pool's threads less that many CPUs, rounded up, and the threads it leaves out wait without polling, since another thread taking a graph thread's CPU would hold that layer's barrier. Grouped prefill and the cache executor dispatch through the same phases. The participants take no lock: thread 0 publishes each phase in one atomic word, and the others poll it for up to 3 ms after a phase, then park on it through the OS's wait-on-address primitive, so one wake reaches all of them.

Placement is ggml's. `-t` and `-tb` set the decode and batch thread counts, `-C` and `-Cb` their CPU masks, and `--cpu-strict` and `--cpu-strict-batch` place thread i on the i-th CPU of its mask in increasing order; `--prio` and `--poll` set priority and polling. The sink keeps only its own I/O thread, its prefetch readers and, on unified memory, a watch thread, all placed by `cpu.io_cpus`.

Thread 0 launches a decode layer's work on the CUDA cache tier itself. The tier's worker and upload threads run on the process's CPUs other than thread 0's (all of them when none is left), set at the tier's first layer and again whenever thread 0's change.

## Batching

Prompt batching lets tokens share weight access. The launch strategy sets the native batch and micro-batch capacities. Each launch's settings stay fixed while it runs; the engine itself sizes its caches to the machine as it goes. A run's native events record placement and prefill; see [native observations](native-observations.md). The settings used in the recorded Mac benchmark runs are listed in [benchmark methodology](../benchmarks/methodology.md#engine-configurations).

## Modules

The runtime extends the llama.cpp snapshot bundled under `engine/`: commit `8884f83` in the history of `main`, which imports upstream llama.cpp `f42e29fdf1`. [NOTICE](../../NOTICE) lists its attribution and the code ported from other sources. InferSSD does not move the snapshot to a newer llama.cpp as a whole. It ports each upstream change it needs on its own, and the commit that ports it names the upstream commit, so `git log --grep=<upstream commit>` finds it. `git diff 8884f83:<path> HEAD:engine/<path>` shows how a bundled file differs from the snapshot.

| Layer | Directory | Owns |
| --- | --- | --- |
| Core | `engine/ggml/src/ggml-ssd/store` | Immutable per-context source indexes (GGUF headers, packs, alias indexes) and the expert layout: each routed layer's format and every expert role's place, described once at load for every executor |
| Core | `engine/ggml/src/ggml-ssd/io` | One read ring per OS (io_uring through system calls, IoRing or overlapped `ReadFile`, reader threads), an instance per reader; portable pread |
| Core | `engine/ggml/src/ggml-ssd/host` | Process host arbiter, per-context leases, expert cache and page accounting |
| Core | `engine/ggml/src/ggml-ssd/place` | Shared placement cost evaluation, learning state and prefetch decisions |
| Core | `engine/ggml/src/ggml-ssd/stream` | The weights a context keeps in host memory or on the drive, streamed to its GPU for each graph: the device ring their copies land in, ahead of their use, and their counters |
| Core | `engine/ggml/src/ggml-ssd/settings`, `telemetry` | Immutable validated settings, source receipts and owned JSONL writers |
| Executors | `engine/ggml/src/ggml-cpu/ssd`, `engine/ggml/src/ggml-cuda/ssd`, `engine/ggml/src/ggml-vulkan`, `engine/ggml/src/ggml-ssd/gpu` | CPU scheduling and compute, the resident expert VRAM tier for CUDA, HIP/ROCm and discrete Vulkan, and the shared GPU lane for unified-memory Vulkan and Metal |
| Runtime | `engine/src/ssd` | Context assembly, backend registry binding, model sources, model adaptation, graph admission and diagnostics; a model's facts from its headers alone (`--ssd-model-facts`), which the launch strategy reads; where a model without routed experts keeps its layers (the GPU's memory as far as it has room, else pinned host memory within the host budget, else the drive) |
| llama extensions | `engine/src/inferssd` | KV state codecs and positional state serialization |
| Common | `engine/common/inferssd` | CLI glue, model chat parsing, reasoning budgets |
| Server | `engine/tools/server/inferssd` | Prompt cache, checkpoints and request lifecycle |
| Framework | `framework/src/inferssd` | Standard-library Python package: machine probes (`machine/`), launch strategy (`strategy/`), typed settings (`configuration/`), telemetry readers (`telemetry/`), and owned launch (`launch/`, `app/`) |

## Dependency direction

Core code depends only on ggml-base and platform facilities. A CPU executor never links CUDA; a CUDA executor never links CPU. The runtime obtains immutable, size-checked provider tables from the same build through the ordinary backend registries and supplies context-owned services. The scheduler calls a borrowed hook table, so ggml-base has no dependency on the core implementation. Kernels stay in their backend.

Model-specific SSD requirements are described in `engine/src/ssd/model-adapter.h`: expert layout and quantization relationships, and activation and normalization requirements, are validated before the shared MoE bridge creates an executor node. The context uses the same descriptor for its early support check. Executors consume validated operations rather than model identities; the ordinary shared MoE implementation remains in place.

`engine/ggml/src/ggml-ssd/place/runtime-policy.h` owns numeric learning state and placement and prefetch decisions. Executors supply workload, resource and measured cost inputs, execute the returned request and rank plans using their own caches, readers and workers, then publish feedback at fixed update points. Policy code holds no sink, device, file or worker handles. All executors share one placement evaluator, so they apply the same cost arithmetic and selection thresholds.

Run `python3 scripts/ci/check-layering.py` to check these boundaries.

## Runtime ownership

The context owns sources, host registration, the telemetry writer, transport and diagnostics; executors borrow them. A precompute transaction restores touched and purged KV metadata without allocating, and it ends before compute submission. Stateful memory that cannot roll back a submitted failure clears the affected sequences for checkpoint restore or replay. Backend destruction quiesces transport before destroying CUDA streams. The writer and source descriptors close after all borrowers stop.

Allocation admission precedes allocation and first touch; committed allocations invalidate learning intervals when they are later freed or replaced. An admission that does not fit first has the context's expert caches give room back: the executor registers their reclaimer with the context's host client, so every allocation, including the CPU backend's work buffer, gets that room without asking for it. Linux uses finite cgroup constraints; macOS and Windows use the process envelope described in [configuration](../reference/configuration.md).

## Settings and deployment

Production configuration uses the typed `inferssd-settings 1` format described in [configuration](../reference/configuration.md). Retired environment names are rejected by name without reporting their values. Only `INFERSSD_DEBUG` and `INFERSSD_TRACE_DIR` are observation channels, and trace or profile output requires an owned telemetry writer. The server's `INFERSSD_USAGE_DIR` selects where it records [usage events](../reference/usage-events.md) for its host. Options inherited from llama.cpp keep their upstream behavior.

Deployment paths and capabilities are declared as explicit [engine resources](../reference/engine-resources.md), so the installed framework needs no source checkout. Native probes live in `engine/tools/inferssd-probe` and run only when requested.

The DeepSeek and Muse benchmark configurations retain native expert routing. Throughput alone does not establish model quality; record numerical checks, exact settings and workload evidence alongside each experiment.
