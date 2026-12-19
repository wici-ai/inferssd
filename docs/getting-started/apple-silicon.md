# Apple Silicon deployment

Apple Silicon uses the same `inferssd serve` and `cli` commands and typed
settings contract as Linux, and the same static settings for each launch.

```sh
cmake --preset macos-metal
cmake --build build-macos-metal --target inferssd-server inferssd-cpuprobe inferssd-ssdprobe --parallel 4
python3 -m pip install ./framework
python3 scripts/dev/engine-resources.py --build build-macos-metal --output engine-resources.json
inferssd serve --help
```

Use `--resources engine-resources.json` and `-m` pointing to the first GGUF
shard. All shards must be present. The launcher selects a [model profile](../models/compatibility.md)
from the GGUF architecture and routed expert layout.
Dense decoders without routed experts also launch without a profile. Each launch writes
to a new run directory. Settings are optional. See the
[quick start](quickstart.md#prepare-a-launch).

The engine indexes routed experts from the GGUF headers without copying model weights.
The `dsv` and `muse` profiles use chat templates from the deployment resources.
Other profiles keep the chat template embedded in the GGUF.

Metal computes the dense layers. The CPU sink streams and caches routed experts within
the [host memory budget](../reference/configuration.md), and decode computes them
[where that cache holds them](../architecture/overview.md#decode-in-the-ram-cache) on Metal. The
[GPU lane](../architecture/overview.md#the-gpu-lane) can run a prompt's heavy experts there.
There is no cross-layer resident GPU VRAM tier on macOS.
The launch chooses the decode `-t` and prefill `-tb` thread counts; macOS cannot
pin threads to CPUs, and `cpu.io_cpus` is only validated. Model-specific memory envelopes need
measured memory evidence and are not inferred from machine RAM alone.

Earlier environment-driven launch scripts are not supported interfaces. Copies
kept under `framework/tests/fixtures` are test inputs only; do not run them as
production commands. See [deployment resources](../reference/engine-resources.md) for a wheel
installation that works without a checkout and
the [benchmark tool](../../scripts/bench/README.md) to measure performance.
