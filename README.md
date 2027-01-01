<h1 align="center">Large MoE models, powered by your SSD</h1>

<p align="center">
  <a href="https://wici.ai">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/assets/wicissdinfer-dark.png">
      <img src="docs/assets/wicissdinfer.png" width="600" alt="InferSSD">
    </picture>
  </a>
</p>

<p align="center">
  <a href="https://wici.ai/wici-infer#app-download"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/links/download-dark.svg"><img src="docs/assets/readme/links/download-light.svg" alt="Download app"></picture></a>
  <a href="https://wici.ai/inferssd"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/links/website-dark.svg"><img src="docs/assets/readme/links/website-light.svg" alt="Website"></picture></a>
  <a href="https://wici.ai/research"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/links/blog-dark.svg"><img src="docs/assets/readme/links/blog-light.svg" alt="Blog"></picture></a>
  <a href="https://discord.gg/wici"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/links/discord-dark.svg"><img src="docs/assets/readme/links/discord-light.svg" alt="Discord"></picture></a>
  <a href="https://join.slack.com/t/wici-ai/shared_invite/zt-4f2e7ob2s-9nUg35Phqyqt4EI6qUjw5w"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/links/slack-dark.svg"><img src="docs/assets/readme/links/slack-light.svg" alt="Slack"></picture></a>
  <a href="LICENSE"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/links/license-dark.svg"><img src="docs/assets/readme/links/license-light.svg" alt="Apache-2.0"></picture></a>
  <a href="docs/README.zh-CN.md"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/links/language-dark.svg"><img src="docs/assets/readme/links/language-light.svg" alt="简体中文"></picture></a>
</p>

**Run models larger than your RAM or VRAM.** InferSSD builds on [llama.cpp](https://github.com/ggml-org/llama.cpp) to run large mixture-of-experts (MoE) models from SSD, using standard GGUF files. Chat in the terminal or browser, or connect coding agents such as Codex and Claude Code through its OpenAI- and Anthropic-compatible APIs. InferSSD supports <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/systems/macos-dark.svg"><img src="docs/assets/readme/systems/macos-light.svg" align="absmiddle" alt="macOS"></picture> (Metal), <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/systems/windows-dark.svg"><img src="docs/assets/readme/systems/windows-light.svg" align="absmiddle" alt="Windows"></picture> (CUDA, Vulkan), <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/systems/linux-dark.svg"><img src="docs/assets/readme/systems/linux-light.svg" align="absmiddle" alt="Linux"></picture> (CUDA, ROCm, Vulkan) and <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/systems/freebsd-dark.svg"><img src="docs/assets/readme/systems/freebsd-light.svg" align="absmiddle" alt="FreeBSD"></picture> (Vulkan).

## Models

Tested models by published parameter count:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/models/chart-dark.svg">
  <img src="docs/assets/readme/models/chart-light.svg" width="838" alt="Published parameter counts and active parameters per token for each tested model">
</picture>

<details>
<summary><b>Recommended GGUF downloads</b></summary>

<!-- After editing this list, run scripts/dev/readme-images.py to redraw the chart. -->

- **Ergo** (1.1T, 55B active): [ggml-org](https://huggingface.co/ggml-org/Ergo-GGUF)
- **Muse-Spark-Open** (816B, 42B active): [Unsloth](https://huggingface.co/unsloth/Muse-Spark-Open-816B-A42B-GGUF)
- **DeepSeek-V4.1-Flash-1017** (763B, 8–16B active): [Unsloth](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) · [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF)
- **DeepSeek-V4.1-Flash-1214** (763B, 8–16B active): [Unsloth](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) · [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) · [ggml-org](https://huggingface.co/ggml-org/DeepSeek-V4.1-Flash-1214-GGUF)
- **NemoChonk-Flash-Preview** (422B, 24B active): [ggml-org](https://huggingface.co/ggml-org/NemoChonk-Flash-422B-A24B-Preview-GGUF)
- **GLM-5.3-Flash** (320B, 18B active): [Unsloth](https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF)
- **Hy4.1-flash** (220B, 12B active): [AngelSlim](https://huggingface.co/AngelSlim/Hy4.1-flash-GGUF)
- **Qwen3.8-Flash-Next** (125B, 6B active): [Unsloth](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) · [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)
- **NemoChonk-Nano-Preview** (95B, 6.7B active): [Unsloth](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) · [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) · [ggml-org](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF)
- **Qwen3.6-35B-A3B** (35B, 3B active): [Unsloth](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF)
- **Qwen4-35B-A3B** (35B, 3B active): [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)
- **MiniCPM-o 5.5** (35B, 3B active): [OpenBMB](https://huggingface.co/openbmb/MiniCPM-o-5_5-gguf)
- **Muse-Glimmer-1.5-30B** (30B): [Meta](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) · [Unsloth](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) · [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF)
- **Inkling-2-Mini** (26B, 3.4B active): [Unsloth](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) · [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF)
- **Gemma 4 E4B** (7.5B): [Google](https://huggingface.co/google/gemma-4-E4B-it-qat-q4_0-gguf)

</details>

InferSSD also runs other models, and GGUF files from other providers. [Supported models](docs/models/compatibility.md) lists every supported architecture.

## Performance benchmarks

The [latest release](https://github.com/wici-ai/inferssd/releases/latest) lists prefill and decode speeds by model and test machine. To measure your own machine, use the [benchmark tool](scripts/bench/README.md); the [benchmark methodology](docs/benchmarks/methodology.md) defines the measurements.

## Get started

**Desktop app.** [WiCi Infer](https://wici.ai/wici-infer) is a free app for macOS (Apple silicon) and Windows (x64), built on InferSSD. It sets up the engine, downloads models and runs chat, with no terminal. [Download for macOS](https://appapi.wici.ai/versioning/wici-infer/redirect/macos-latest) · [Download for Windows](https://appapi.wici.ai/versioning/wici-infer/redirect/windows-latest)

**Command line.** On macOS or Linux:

```sh
curl -fsSL https://github.com/wici-ai/inferssd/releases/latest/download/install.sh | sh
```

On Windows, in PowerShell:

```powershell
irm https://github.com/wici-ai/inferssd/releases/latest/download/install.ps1 | iex
```

On macOS 15 or later on Apple silicon and on Windows 10 or 11 x64, the installer downloads the release's prebuilt [macOS](docs/getting-started/macos-package.md) or [Windows](docs/getting-started/windows-package.md) package, with no developer tools. The Windows package supports CUDA and Vulkan; ROCm on Windows is in progress. On Linux it builds the release from source for the machine's CPU and GPU, which takes about 2 to 12 minutes and needs Git, Python 3.9 or later, a C/C++ compiler, systemd with cgroup v2, and the CUDA toolkit or the ROCm HIP SDK for the GPU. The installer works in a private environment and uses no `sudo`. Follow the printed PATH instruction if it shows one. On Linux with an NVIDIA GPU, the release's [Docker image](docs/getting-started/docker.md) runs it with no build. On FreeBSD, run `inferssd-server` directly; the `inferssd` launcher does not support it.

Then start a model:

```sh
# Download a model and chat in your terminal
inferssd chat -hf unsloth/Qwen4-35B-A3B-GGUF

# On later visits, choose a downloaded model or reuse a running server
inferssd chat

# Or start the web UI and the APIs at http://127.0.0.1:8080
inferssd serve -hf unsloth/Qwen4-35B-A3B-GGUF
```

Use `inferssd models` to list local models and `inferssd doctor` to check the installation.
To use a local model with a coding client, see [terminal chat and coding clients](docs/getting-started/quickstart.md#terminal-chat-and-coding-clients).

`-hf` downloads and runs `mrfakename/DeepSeek-V4.1-Flash-1017-GGUF` (Q8_0), `unsloth/Muse-Spark-Open-816B-A42B-GGUF` (UD-Q4_K_XL), `AngelSlim/Hy4.1-flash-GGUF` (Q4_K_M), `unsloth/Qwen3.6-35B-A3B-GGUF` (UD-Q4_K_XL), `bartowski/Qwen3.8-Flash-Next-GGUF` (IQ4_XS), `unsloth/Qwen4-35B-A3B-GGUF` (UD-Q4_K_M), `openbmb/MiniCPM-o-5_5-gguf` (Q4_K_M), `meta-models/Muse-Glimmer-1.5-30B-GGUF` (INT4-Q4_K) and `google/gemma-4-E4B-it-qat-q4_0-gguf`.

To load a [model](#models) with `-m`, download all shards of one quantization to the same folder and pass the first shard. For ISTA-DASLab's Qwen4 and DeepSeek builds, follow the provider's instructions for the shared embedding file (pass it with `--ple`, or link or copy it under the final shard name where required: `-00002-of-00002.gguf` for Qwen4, `-00006-of-00006.gguf` for DeepSeek-V4.1-Flash-1017).

For example, to run Unsloth's DeepSeek UD-IQ1_S:

```sh
hf download unsloth/DeepSeek-V4.1-Flash-1017-GGUF --include "UD-IQ1_S/*" --local-dir ~/models/deepseek
inferssd serve -m ~/models/deepseek/UD-IQ1_S/DeepSeek-V4.1-Flash-1017-UD-IQ1_S-00001-of-00005.gguf
```

With `serve`, open `http://127.0.0.1:8080` in your browser, point an OpenAI-compatible client at `http://127.0.0.1:8080/v1`, or point an Anthropic-compatible one at `http://127.0.0.1:8080`. Add `--host 0.0.0.0` to reach it from other devices on your network; the API has no authentication, so anyone who can reach the port can use it.

The first `-hf` run downloads the model files to `~/.local/share/inferssd/models` (`%LOCALAPPDATA%\inferssd\models` on Windows) and measures your machine. Use `--model-dir /path/on/ssd` to choose the drive. There is no memory setting to choose: InferSSD uses the memory available. Stop with **Ctrl+C**, or `/exit` in chat.

See the [quick start](docs/getting-started/quickstart.md#one-command-installation) for upgrades and uninstalling.

## Further reading

- [Documentation index](docs/README.md)
- [How it works](docs/architecture/overview.md)
- [Benchmark methodology & archives](docs/benchmarks/methodology.md)
- [Quick start](docs/getting-started/quickstart.md)
- [Supported models](docs/models/compatibility.md)
- [Versions and engine resources](docs/reference/engine-resources.md)

## Contributing

Contributions are welcome, including hardware results and improvements to expert I/O, caching, and batching. See the [engineering and contribution guide](AGENTS.md).

## Acknowledgments and license

Built on [llama.cpp and ggml](https://github.com/ggml-org/llama.cpp), with thanks to their contributors and the model-adaptation community.

InferSSD is licensed under [Apache-2.0](LICENSE); bundled llama.cpp/ggml and other third-party components keep their original licenses and notices; see [NOTICE](NOTICE). Model weights remain subject to their publishers' licenses.
