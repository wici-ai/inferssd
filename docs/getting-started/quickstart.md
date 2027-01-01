# Quick start

[Back to README](../../README.md)

Every platform uses `wici-ai/inferssd`. A release has one version, `<yymmdd>.<build>`, and one tagged commit across platforms. Use the
[one-command installation](#one-command-installation), or build manually for
**[Apple Silicon](#apple-silicon)** / **[Linux / NVIDIA](#linux--nvidia)** / **[Linux / AMD](#linux--amd)** /
**[Windows](#windows)** and [prepare a launch](#prepare-a-launch).

## Before you start

- For a manual source build, install Git, CMake, Ninja, a C/C++ compiler, and Python 3.9 or later. macOS also needs the Xcode Command Line Tools; Linux needs a compatible CUDA toolkit on a machine with an NVIDIA GPU, or the ROCm HIP SDK on a machine whose AMD GPU runs on ROCm. Prebuilt macOS and Windows packages need none of these tools.
- Choose a [tested GGUF checkpoint](../../README.md#models). `cli -hf` and `serve -hf` download all shards of a model's quantization. For offline launches with `-m`, obtain a complete local copy and keep all shards together.
- Plan storage for the checkpoint. The benchmarked DeepSeek GGUF files take about **473 GiB**; an optional DeepSeek expert pack adds about **269 GiB**, and a Muse pack about **450 GiB**. The framework can index GGUF experts directly, so a pack is optional and must match its source checkpoint.
- Choose CPU, cache and process-memory budgets for your machine. The settings in the [benchmark archive](../benchmarks/methodology.md#engine-configurations) describe their recorded runs, not universal deployment defaults.

## One-command installation

```sh
curl -fsSL https://github.com/wici-ai/inferssd/releases/latest/download/install.sh | sh
```

On Windows, in PowerShell:

```powershell
irm https://github.com/wici-ai/inferssd/releases/latest/download/install.ps1 | iex
```

A release includes prebuilt [macOS](macos-package.md) and [Windows](windows-package.md)
packages from the same tagged commit. Its installers download that version without developer
tools on Apple Silicon macOS 15 or later and Windows 10 or 11 x64. Linux builds from source, or
runs the release's [Docker image](docker.md) on a machine with an NVIDIA GPU.
The installer on `main` installs the latest published package:

```sh
curl -fsSL https://raw.githubusercontent.com/wici-ai/inferssd/main/scripts/install.sh | sh
```

The Windows installer downloads the precompiled [Windows package](windows-package.md),
including its own Python runtime, native engine, probes and runtime DLLs. It does not compile
or require Git, Python, Visual Studio or a Vulkan SDK. On a machine with an NVIDIA GPU whose
driver is at least the CUDA package's minimum it installs the CUDA package; otherwise the
Vulkan package, which also runs on the CPU, and it says when a newer NVIDIA driver would give
CUDA. Its package lists are `latest-windows-cuda.json` and `latest-windows-vulkan.json` under
`https://appapi.wici.ai/versioning/inferssd/config/` on `main`; a release's installer
pins its own release manifests instead.
`INFERSSD_PACKAGES` can select another list. A missing package list reports an error rather
than silently starting a source build.

A source build checks for a C/C++
compiler, Git, Python 3.9+ with `venv`, and the platform toolchain. On macOS,
the Xcode Command Line Tools must be installed. The engine is built for the machine's GPUs, as the
[machine profile](../reference/machine-profile.md) lists them: for an NVIDIA GPU with CUDA, which
needs `nvcc` on PATH, under `/usr/local/cuda`, or through `CUDACXX`; for an AMD GPU on
ROCm (ROCm installed, so its `rocminfo` is on PATH) with ROCm, which needs the HIP SDK's
`hipconfig` on PATH or its `clang++` through `HIPCXX`; for another AMD or an Intel GPU
with Vulkan, when the Vulkan SDK's `glslc` is on PATH; and for the CPU alone otherwise.
The [Linux runtime requirements](#linux-requirements) still apply. On Windows,
see the [Windows requirements](#windows); there the installation root is
`%LOCALAPPDATA%\inferssd` and the command is `inferssd.cmd` in its `bin` directory.

CMake, Ninja, Hugging Face support and the framework are installed into a private
virtual environment under `~/.local/share/inferssd/releases`. The installer
builds the server and machine probes, creates the engine descriptor, and installs
`~/.local/bin/inferssd`. If that directory is not on PATH, run the export printed
by the installer and add it to your shell profile. It does not edit shell profiles
or install system packages.

```sh
inferssd chat -hf unsloth/Qwen4-35B-A3B-GGUF
inferssd serve -hf unsloth/Qwen4-35B-A3B-GGUF

# Muse selects UD-Q4_K_XL automatically
inferssd chat -hf unsloth/Muse-Spark-Open-816B-A42B-GGUF

# One response, then stop the owned server
inferssd chat -hf unsloth/Qwen4-35B-A3B-GGUF -p 'Explain MoE.' -n 256

# Existing local weights, including fully offline launches after installation
inferssd serve -m /path/on/ssd/model-00001-of-00010.gguf
```

`-hf` defaults to the tested quantization for catalogued repositories (see [Supported models](../models/compatibility.md)) and also accepts other Hugging Face GGUF repositories via `-hf owner/name[:quantization]` (such as `:Q8_0` or `:UD-Q4_K_XL`). To select an exact file, use `-hf owner/name -hff path/to/model.gguf` (`--hf-file` is an alias for `-hff`). The launcher fetches repository
metadata, pins the resolved commit, checks the complete shard set and disk space,
then downloads just those GGUF files. It never downloads every quantization.
The first shard's local directory is printed; use `-m` with that path to avoid
contacting Hugging Face on subsequent launches. Model access uses the standard
Hugging Face token store or `HF_TOKEN`. `--revision` pins a model revision;
`--model-dir` chooses storage. Keep all shards together and do not edit them.

Downloads use the Hub client's local metadata and resume support. The disk check
conservatively reserves the full size of unfinished shards plus 1 GiB, so a
partially downloaded shard may require more free space than its remaining bytes.
The engine reads the routed experts from these files directly; no expert pack is needed.

Both commands use the owned runtime, machine measurement, model profile
selection and the chat template in the GGUF. They need no memory settings: the engine
uses the memory it finds available and keeps its own margin for the host. The
runtime enforces its Linux cgroup requirements; on Windows a job object holds the
owned processes and their memory budget.

Use `--context`, `--settings`, `--set`, `--machine` and `--reprofile` to override
launch choices. `--resources` selects a manually built engine descriptor. The
server listens on loopback port 8080 (`--port` changes it). `serve --host 0.0.0.0`
also accepts other devices on your network, without authentication: anyone who
can reach the port can use the API. A terminal session stops only the server it started.
Each launch keeps its receipts under `~/.local/share/inferssd/state/runs`.

`inferssd --version` prints the installed version. Rerun the installer to upgrade. Builds and
packages use a new release directory and publish the command only after their checks; a failed
build or download keeps the previous command. Windows retains prior release directories;
macOS keeps the release it replaced and removes older ones. Model downloads are retained.
For a branch or tag, download the installer
and set `INFERSSD_REF` when running it; `INFERSSD_FROM_SOURCE=1` builds `main` from source on a
Mac or Windows too. Optional `INFERSSD_HOME`, `INFERSSD_BIN_DIR`, and `INFERSSD_JOBS` select the
installation root, command directory and compilation parallelism (default 4).

To uninstall, stop active sessions, remove the `inferssd` command from the chosen
bin directory, and remove the installation's `releases`, `current` and `state`
entries. Keep `models` to preserve downloaded weights. Prompt caches and machine
measurements use the framework's existing cache locations; see
[machine profiles](../reference/machine-profile.md) and [configuration](../reference/configuration.md).

## Terminal chat and coding clients

Run `inferssd chat` in a terminal. Press Enter to use the first choice or type
its number. A verified local server comes first. With no running server, select a
downloaded model to launch it for this session. Use `q` to leave the menu.
With an empty library, provide `-m FILE` or `-hf OWNER/REPO` once.

```sh
inferssd models
inferssd chat --model-dir /path/to/models
inferssd chat -m /path/to/model.gguf -p "What is a token?" -n 80
```

The default model directory is `models` beneath the installation root
(`INFERSSD_HOME` when set). The picker groups the root files and each top-level
subdirectory separately. It lists complete GGUF sets by file name, keeps
projectors and drafts out of the choices and never downloads on selection.
To load a projector, pass `--mmproj FILE` when starting the model.

Use `/status` for the model, address and context limit per slot. `/retry`
replaces the last successful answer only after the new response completes.
`/clear` and `/reset` forget local history. `/help` lists commands. Exit with
`/quit`, `/exit`, EOF or Ctrl+C. The original `inferssd cli -m FILE` and
`inferssd cli -hf OWNER/REPO` remain available for existing scripts.

For a persistent session, run `inferssd serve -m /path/to/model.gguf --port 18080`
in one terminal. In another terminal with the same data directory, try the following
commands one at a time.

```sh
inferssd chat --attach --port 18080 -p "Say hello"
inferssd doctor --port 18080 --agent codex
inferssd start codex --attach --port 18080
inferssd start claude --attach --port 18080
```

`--attach` requires a ready `serve` on 127.0.0.1 (default port 8080). It never
starts or reconfigures a server. Omit loading options such as `--context`,
`--set` and `--model-dir`. Restart servers from earlier releases with the new
`serve` command to enable discovery. LAN listeners and private sessions stay
out of the menu. To switch models, stop the existing server in its own terminal.

Install Codex CLI or Claude Code separately and put its executable on PATH.
Use `inferssd start codex` or `inferssd start claude` from your project.
Each reuses a single verified service automatically, or offers local model
selection and starts a temporary server. You can also specify `-m` or `-hf`.
Choose a model with tool support and enough context for the client's instructions.
The clients run in your working directory. Each gets temporary provider settings
and a local endpoint. Personal plugins, sign-in and history may be unavailable.
Managed policies still apply. Review tool permissions and network access in
the client. Closing the client ends a temporary server and removes its temporary settings.

For scripts use `chat -p` with `-m`, `-hf` or `--attach`. Only the answer
streams to stdout. Check the exit code before using a partial response.
`models --json` and `doctor --json` each print one JSON object with
`schema_version: 1` and a `models` or `checks` array. A missing local server is
a warning by default. `doctor --agent` checks for both the client and a ready
server. `doctor --port` requires a server on that port. The new commands return
0 on success, 1 on runtime failure, 2 on invalid usage and 130 on interrupt.
`start` forwards the client's exit code.

## Manual source installation

```sh
git clone --branch main https://github.com/wici-ai/inferssd.git
cd inferssd
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install ./framework
```

## Apple Silicon

Install the command-line developer tools, then CMake and Ninja (for example with Homebrew):

```sh
xcode-select --install
brew install cmake ninja
```

Build the Metal backend and describe the resulting deployment:

```sh
cmake --preset macos-metal
cmake --build build-macos-metal --target inferssd-server inferssd-cpuprobe inferssd-ssdprobe --parallel 4
python3 scripts/dev/engine-resources.py \
  --build build-macos-metal --output engine-resources.json
```

A launch applies static typed settings across Linux, macOS, and Windows. On Apple Silicon, Metal runs the dense layers and decode's routed experts, and can accelerate a prompt's heavy experts via the [GPU lane](../architecture/overview.md#the-gpu-lane). The CPU sink streams routed experts from SSD so unified memory need not hold the full expert set. See [Apple Silicon deployment](apple-silicon.md) for cache and thread settings.

## Muse on Mac

Use the same Metal build and point `-m` at the first Muse GGUF shard; the launch selects the `muse` profile from the GGUF's architecture. Keep the complete shard set and use a separate source index or matching pack for each checkpoint.

## Windows

The prebuilt packages run on Windows 10 and later x64 and use GPU drivers for GPU
inference: an NVIDIA GPU runs the CUDA package, any other GPU the Vulkan package; CPU inference
is also available. It runs the same `inferssd profile`, `inferssd cli` and
`inferssd serve` as the other platforms. The desktop app uses the real executable at
`%LOCALAPPDATA%\inferssd\current\bin\inferssd.exe`; the installer also supplies
`%LOCALAPPDATA%\inferssd\bin\inferssd.cmd` for terminal use.

An explicit source build needs Git, Python 3.9 or later, LLVM clang and the Visual Studio C++
build tools with a Windows SDK of 10.0.22000 or later, for the `IoRing` read path. It builds
for the machine's GPUs, as on Linux: with an NVIDIA GPU it uses CUDA and needs the CUDA
toolkit (`CUDA_PATH`); with another GPU it uses Vulkan when the
[Vulkan SDK](https://vulkan.lunarg.com/) is installed (`VULKAN_SDK` set). Set
`INFERSSD_FROM_SOURCE=1` or `INFERSSD_REF` to request this developer path.

From a Visual Studio x64 developer prompt, with CMake and Ninja on PATH:

```bat
cmake --preset windows-llvm
cmake --build build-windows-llvm --parallel 4 --target inferssd-server inferssd-cpuprobe inferssd-ssdprobe
python scripts\dev\engine-resources.py --build build-windows-llvm --output engine-resources.json
```

Add `-DGGML_VULKAN=ON` to the first command to build the Vulkan backend. For an NVIDIA GPU use
the `windows-cuda` preset and build directory instead, and add the `inferssd-memprobe` target.

## Linux / NVIDIA

The launcher has [system requirements](#linux-requirements). Ensure the CUDA compiler is available to CMake; set `CMAKE_CUDA_ARCHITECTURES` if your toolchain needs an explicit target for your GPU.

```sh
cmake --preset linux-cuda
cmake --build build-linux-cuda --parallel 4 \
  --target inferssd-server inferssd-cpuprobe inferssd-ssdprobe inferssd-memprobe
python3 scripts/dev/engine-resources.py \
  --build build-linux-cuda --output engine-resources.json
```

For an AMD GPU on ROCm, see [Linux / AMD](#linux--amd). Without either, build
`--preset linux-cpu` and leave out `inferssd-memprobe`; add `-DGGML_VULKAN=ON` with the
Vulkan SDK to run an AMD or Intel GPU through Vulkan.

### Try Kimi K3 text generation on one NVIDIA GPU

Keep all 14 shards of the [UD-IQ1_S GGUF](https://huggingface.co/unsloth/Kimi-K3-GGUF/tree/a0836360ce58dfec088d966a97f2ddc8a606279b/UD-IQ1_S) together.
Use the first shard with the Python package and CUDA engine built from this checkout:

```sh
CUDA_VISIBLE_DEVICES=0 inferssd cli --resources engine-resources.json \
  -m /path/to/UD-IQ1_S/Kimi-K3-UD-IQ1_S-00001-of-00014.gguf \
  --context 512 -p "What is 2 + 3? Reply with just the number." -n 32
```

K3 can spend a short output budget on reasoning. If the command stops before printing a final answer,
increase `-n`. For repeated prompts, use `inferssd serve` to keep the expert cache loaded between requests.

The launcher fits the backbone layers to available GPU memory and uses SSD-backed routed experts.
If part of the backbone stays on the CPU and decode repeatedly faults its weights back in,
try `--set host.headroom_mib=20480` to reserve 20 GiB of host memory from the expert cache.

## Linux / AMD

An AMD GPU that ROCm supports runs the same engine as an NVIDIA GPU: ggml's HIP backend
builds the CUDA backend's sources, the expert VRAM tier included, for AMD's GPUs. Install
ROCm with its HIP SDK (for example with `amdgpu-install --usecase=rocm`); the kernel's
`amdgpu` driver must support the GPU. The preset builds for the GPUs of the machine it
runs on; set `GPU_TARGETS` (for example `gfx1201`) to build for others. It keeps ggml's
default of no HIP virtual memory management (`GGML_HIP_NO_VMM`): on ROCm 7.2.4 with the
kernel's own `amdgpu` driver, an RDNA4 GPU faults on memory mapped through it, although it
reports support. Without it the backend's memory pool reserves a graph's memory as one
allocation before the graph runs, as the CUDA backend's pool maps it.

```sh
HIPCXX="$(hipconfig -l)/clang++" cmake --preset linux-rocm
cmake --build build-linux-rocm --parallel 4 \
  --target inferssd-server inferssd-cpuprobe inferssd-ssdprobe inferssd-memprobe
python3 scripts/dev/engine-resources.py \
  --build build-linux-rocm --output engine-resources.json
```

Without ROCm, an AMD GPU can run via Vulkan. Discrete Vulkan GPUs use the resident expert VRAM tier. Integrated GPUs can share prompt processing and, where supported, decode work with the CPU through the [GPU lane](../architecture/overview.md#the-gpu-lane).
The [resource prerequisites](../development/testing.md#resource-prerequisites) describe I/O, cgroup and pinned-memory requirements.

### Linux requirements

On Linux the launch runs the server in a systemd scope whose memory limit is the policy's `memory_budget_bytes` and which forbids the server to swap; other programs may still use swap. Without systemd as the init system, as in a container, the launch runs the server in the cgroup it starts in, which must have that memory limit and no swap; `serve` and `cli` take its limit as the budget. For Docker, see [Docker](docker.md). The systemd scope needs:

- systemd as the init system. WSL without systemd enabled does not provide it.
- The cgroup v2 unified hierarchy. It is the default on current distributions, for example Ubuntu 22.04 and later, Debian 11 and later, Fedora and RHEL 9.
- When you do not launch as root: a systemd user manager for your account (a login session, or `loginctl enable-linger`), with the memory controller delegated to it (`Delegate=memory` in a `user@.service` drop-in if your distribution does not already delegate it).

The launcher checks these before it starts the server and reports the first one that is missing.

## Prepare a launch

A source build runs with `inferssd serve` or `inferssd cli`, like an installed one. Point `--resources` at the descriptor written above and `-m` at the model's first GGUF shard.

The first launch on a machine starts by measuring it: CPUs, memory, GPUs and the drive that holds the model. This takes one to three minutes and prints its progress; the result is saved, and later launches reuse it. Each launch then chooses thread counts, CPU placement and similar machine-dependent settings from that measurement and the model. These choices do not change the model's output. The launch finds the measuring tools next to `inferssd-server`, which is why the build commands above build them too. See [machine profile](../reference/machine-profile.md) for what is measured, `--reprofile` and `--machine`.

Settings are optional. A settings file fixes every value it lists, so list only the values you want to fix; the rest are chosen for your machine at each launch. The [configuration guide](../reference/configuration.md) lists every setting and its default. Pass your file with `--settings settings.ssd`, or one value with `--set key=value`.

For DeepSeek:

```sh
inferssd serve \
  --resources engine-resources.json \
  -m /path/to/model-00001-of-00010.gguf
```

For other [supported models](../models/compatibility.md), pass the first GGUF shard.
The launcher reads `general.architecture` and the routed expert layout from the engine.
DeepSeek-V4.1 uses `dsv` with its own sampling defaults (temperature 1.0, top-p 0.95).
Muse Spark uses `muse`. Other routed text decoders use their GGUF architecture name
as the profile, such as `minimax-m3`, `qwen3moe` or `hy_v4_flash`, and keep the GGUF chat template.

Dense decoders such as Gemma 4 E4B can launch without a profile. The context defaults to the largest multiple of 8192, up to the model's trained context, whose KV cache fits memory when full: the KV cache takes memory 8192 tokens at a time as a conversation grows and gives it back when a shorter one starts (in place where the GPU provides growable buffers, or by reallocation otherwise), so a long context costs nothing until a conversation fills it, and the expert caches give it room as it grows. Where the cache cannot grow on demand (for example, transposed V without flash attention or multi-device tensor-split meta buffers), the KV cache holds every token from the start and the context defaults to at most 32768. `--context` sets it. The batch sizes default to what the launch chooses for this machine. The server listens on `127.0.0.1:8080`; `--port` chooses another port, and `--host` another IPv4 address to listen on, `0.0.0.0` for every network interface. Each launch keeps its logs and receipts under `~/.local/share/inferssd/state/runs`, and uses the whole machine: the engine keeps its own margin for the host.

On a profiled multi-GPU CUDA machine, the launcher matches free-memory readings to
CUDA devices by UUID. It subtracts the effective `vram.reserve_mib` from each
card, including idle cards. A settings file or `--set` can override the automatic
reserve. The launcher uses one GPU if the routed model fits there. For larger
models it splits whole layers across discrete GPUs after checking that each
card can hold its assigned dense weights, including the output weights on the
card that owns them. The chosen proportions are passed to the loader. The
engine checks KV cache and working-buffer allocations at runtime. If the
devices include a unified-memory GPU, the launcher selects the visible CUDA
ordinal of the card with the most room. Without usable device identities or
memory readings, the native default is the first visible GPU.
Use `--main-gpu 1` to run on the second visible GPU, or `--split-mode layer` to place
layers and their routed experts across the visible devices. With layer splitting,
`--tensor-split 1,1` gives two devices equal proportions. Each positive proportion
must refer to a device the model loader selects. For example, if it selects only
the discrete GPU on a laptop, `0,1` cannot assign layers to the integrated GPU.
Omitting the proportions
lets the engine split by free device memory. Both `inferssd serve` and `inferssd cli`
accept these options. GPU indices follow the process's CUDA visibility and ordering.
Each participating GPU owns the expert cache for its layers and applies the configured
VRAM tier budget locally. Host memory admission is shared. The native telemetry
file records the visible GPU index on each `ssd.place.layer` event and the number
of GPU routes in each `ssd.prefill.layer` event. If startup reports that the
assigned weights exceed a card's free VRAM, stop the process using that card or
reduce its share (for example, `--tensor-split 1,3` gives GPU 0 about a quarter
of the layers).

If `expert.source` is omitted, the launch sets it to the model's GGUF shards, and the engine indexes their routed experts from the headers without copying weights. Use the [deployment resources guide](../reference/engine-resources.md) when moving binaries and templates outside the checkout.

To create a v1 pack, run the bundled builder on the shards you load. It needs NumPy and PyYAML for the bundled GGUF reader (`python3 -m pip install numpy pyyaml`):

```sh
python3 engine/tools/expert-pack/create-moe-expert-pack.py \
  '/path/to/model-*-of-00010.gguf' -o /path/to/model.expert-pack --align 4096
python3 engine/tools/expert-pack/create-moe-expert-pack.py --inspect -o /path/to/model.expert-pack
```

To launch with the pack, set `expert.source = ["/path/to/model.expert-pack"]` in the settings file. The v1 format records no checkpoint fingerprint, so rebuild the pack whenever the shards change.

Open **http://127.0.0.1:8080** after the server is ready, or point an OpenAI-compatible client at `http://127.0.0.1:8080/v1`. Stop the owned launcher with **Ctrl+C**.
