<p>
  <a href="https://wici.ai/inferssd">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/assets/wicissdinfer-dark.png">
      <img src="docs/assets/wicissdinfer.png" width="245" alt="InferSSD">
    </picture>
  </a>
</p>

# Run large MoE models from your SSD

**InferSSD** is a local inference engine for models that don’t fit in RAM or VRAM. It loads expert weights from GGUF files on demand. Use it with your browser, terminal, Codex, or Claude Code.

<p>
  <a href="https://github.com/wici-ai/inferssd/releases/latest"><img src="docs/assets/readme/overview/releases.svg" alt="Latest release"></a>
  <a href="LICENSE"><img src="docs/assets/readme/overview/license.svg" alt="Apache-2.0"></a>
  <a href="https://discord.gg/wici"><img src="docs/assets/readme/overview/discord.svg" alt="Discord"></a>
  <a href="https://join.slack.com/t/wici-ai/shared_invite/zt-4f2e7ob2s-9nUg35Phqyqt4EI6qUjw5w"><img src="docs/assets/readme/overview/slack.svg" alt="Slack"></a>
</p>

[Install](#get-started) · [API](#api) · [Benchmarks](#performance-benchmarks) · [Models](#models) · [Docs](docs/README.md) · [中文](docs/README.zh-CN.md)

<a href="docs/architecture/overview.md"><img src="docs/assets/readme/overview/expert-streaming.svg" width="100%" alt="InferSSD reads selected experts from SSD into RAM or VRAM for the CPU or GPU to use. See how it works."></a>

## Get started

### 🖥️ Download the desktop app

[WiCi Infer](https://wici.ai/wici-infer) is a free app powered by InferSSD. Download a model and start chatting without a terminal.

<p>
  <a href="https://appapi.wici.ai/versioning/wici-infer/redirect/macos-latest"><img src="docs/assets/readme/overview/macos.svg" alt="Download WiCi Infer for macOS (Apple silicon)"></a>
  <a href="https://appapi.wici.ai/versioning/wici-infer/redirect/windows-latest"><img src="docs/assets/readme/overview/windows.svg" alt="Download WiCi Infer for Windows x64"></a>
</p>

### ⌨️ Install the InferSSD CLI

**macOS / Linux**

```sh
curl -fsSL https://github.com/wici-ai/inferssd/releases/latest/download/install.sh | sh
```

**Windows · PowerShell**

```powershell
irm https://github.com/wici-ai/inferssd/releases/latest/download/install.ps1 | iex
```

Follow any `PATH` instructions the installer prints. On Linux, check the [system requirements](docs/getting-started/quickstart.md#linux-requirements) first. With an NVIDIA GPU on Linux, you can also use [Docker](docs/getting-started/docker.md).

<details>
<summary><b>System requirements and GPU backends</b></summary>

| Platform | Backend | Installation |
| --- | --- | --- |
| <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/systems/macos-dark.svg"><img src="docs/assets/readme/systems/macos-light.svg" align="absmiddle" alt="macOS"></picture> | Metal | [Prebuilt package](docs/getting-started/macos-package.md) for Apple silicon, macOS 15 or later |
| <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/systems/windows-dark.svg"><img src="docs/assets/readme/systems/windows-light.svg" align="absmiddle" alt="Windows"></picture> | CUDA, Vulkan | [Prebuilt package](docs/getting-started/windows-package.md) for Windows 10 or 11 x64 |
| <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/systems/linux-dark.svg"><img src="docs/assets/readme/systems/linux-light.svg" align="absmiddle" alt="Linux"></picture> | CUDA, ROCm, Vulkan | Local build or NVIDIA Docker image |
| <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/systems/freebsd-dark.svg"><img src="docs/assets/readme/systems/freebsd-light.svg" align="absmiddle" alt="FreeBSD"></picture> | Vulkan | Run `inferssd-server` directly. The `inferssd` launcher does not support FreeBSD. |

The macOS and Windows packages need no developer tools. Windows support for ROCm is in development.

On Linux, the installer builds in a private environment without `sudo`, typically in 2–12 minutes. Install Git, Python 3.9 or later with `venv`, a C/C++ compiler and systemd with cgroup v2. GPU builds also need the matching CUDA toolkit, ROCm HIP SDK or Vulkan SDK.

</details>

### 🚀 Run your first model

This example downloads [Qwen4-35B-A3B](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q4_K_M) (`UD-Q4_K_M`, about **35.2 GB**). Leave extra space for the engine and cache.

```sh
inferssd serve -hf unsloth/Qwen4-35B-A3B-GGUF
```

When the server is ready, open [http://127.0.0.1:8080](http://127.0.0.1:8080) in your browser. Press **Ctrl+C** in the terminal to stop the server.

<details>
<summary><b>Terminal chat, model storage and upgrades</b></summary>

To chat in the terminal, run the following command and type `/exit` to quit.

```sh
inferssd cli -hf unsloth/Qwen4-35B-A3B-GGUF
```

The first time you use `-hf`, InferSSD checks your hardware and adjusts to the available memory. To store models on another drive, add `--model-dir /path/on/ssd`. The default folder depends on your operating system.

- **macOS / Linux** · `~/.local/share/inferssd/models`
- **Windows** · `%LOCALAPPDATA%\inferssd\models`

See the [quick start](docs/getting-started/quickstart.md#one-command-installation) to upgrade or uninstall.

</details>

## API

Keep `inferssd serve` running and point your client at the OpenAI- or Anthropic-compatible API. Both use the model you loaded for the web chat.

| Client | API | Base URL |
| --- | --- | --- |
| Codex | OpenAI | `http://127.0.0.1:8080/v1` |
| Claude Code | Anthropic | `http://127.0.0.1:8080` |

**Send a chat request with curl**

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is an SSD?"}],"max_tokens":64}'
```

<details>
<summary><b>Windows PowerShell example</b></summary>

```powershell
$body = '{"messages":[{"role":"user","content":"What is an SSD?"}],"max_tokens":64}'
Invoke-RestMethod http://127.0.0.1:8080/v1/chat/completions `
  -Method Post -ContentType 'application/json' -Body $body
```

</details>

> **Network access.** The API has no authentication by default. Only add `--host 0.0.0.0` on a trusted network. Anyone who can reach the port can use the model.

## Performance benchmarks

Compare **decode speeds in tokens/s** across five machines tested with [InferSSD 261225.846](https://github.com/wici-ai/inferssd/releases/tag/261225.846#performance).

| Test machine | Memory | Qwen4-35B-A3B | DeepSeek-V4.1-Flash-1214 |
| --- | --- | ---: | ---: |
| Core Ultra 5 325 | 32 GB shared | 19.70 | — |
| RTX 5060 Ti | 8 GB RAM + 16 GB VRAM | 102.49 | — |
| RTX 5090 Laptop | 16 GB RAM + 24 GB VRAM | 115.47 | 6.67 |
| MacBook Pro M5 Max | 48 GB unified | 121.14 | 16.64 |
| RTX 5090 | 32 GB RAM + 32 GB VRAM | 173.64 | 20.96 |

The tests used ISTA-DASLab’s `IQ3_XXS` for Qwen4 and `IQ1_M` for DeepSeek (763B). The [quick start](#get-started) uses a different Qwen4 quantization. A dash means the release lists no result.

Each test used the 4K prompt tier and generated 256 tokens. Decode speed covers output tokens 129–256.

[Latest results](https://github.com/wici-ai/inferssd/releases/latest) · [Benchmark your machine](scripts/bench/README.md) · [Methodology and archives](docs/benchmarks/methodology.md)

## Models

A mixture-of-experts (MoE) model activates only a subset of its parameters for each token. The chart shows the total and active parameter counts for tested models.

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
- **Muse-Glimmer-1.5-30B** (30B): [Meta](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) · [Unsloth](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) · [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF)
- **Inkling-2-Mini** (26B, 3.4B active): [Unsloth](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) · [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF)
- **Gemma 4 E4B** (7.5B): [Google](https://huggingface.co/google/gemma-4-E4B-it-qat-q4_0-gguf)

</details>

<details>
<summary><b>Choose a Hugging Face repository or quantization with <code>-hf</code></b></summary>

The [download catalog](framework/src/inferssd/app/catalog.py) sets a tested default for each of these repositories. To pick another quantization, use `-hf owner/name:quantization`.

| Repository | Default quantization |
| --- | --- |
| `mrfakename/DeepSeek-V4.1-Flash-1017-GGUF` | `Q8_0` |
| `unsloth/Muse-Spark-Open-816B-A42B-GGUF` | `UD-Q4_K_XL` |
| `AngelSlim/Hy4.1-flash-GGUF` | `Q4_K_M` |
| `bartowski/Qwen3.8-Flash-Next-GGUF` | `IQ4_XS` |
| `unsloth/Qwen3.6-35B-A3B-GGUF` | `UD-Q4_K_XL` |
| `unsloth/Qwen4-35B-A3B-GGUF` | `UD-Q4_K_M` |
| `meta-models/Muse-Glimmer-1.5-30B-GGUF` | `INT4-Q4_K` |
| `google/gemma-4-E4B-it-qat-q4_0-gguf` | `Q4_0` |

</details>

<details>
<summary><b>Load a local GGUF file with <code>-m</code></b></summary>

Keep all shards of one quantization in the same folder and pass the first shard to `-m`. This example uses the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) to download Unsloth’s DeepSeek UD-IQ1_S files.

```sh
hf download unsloth/DeepSeek-V4.1-Flash-1017-GGUF --include "UD-IQ1_S/*" --local-dir ~/models/deepseek
inferssd serve -m ~/models/deepseek/UD-IQ1_S/DeepSeek-V4.1-Flash-1017-UD-IQ1_S-00001-of-00005.gguf
```

For ISTA-DASLab’s Qwen4 and DeepSeek builds, follow the provider’s instructions for the shared embedding file. Pass it with `--ple`, or link or copy it under the required final shard name ending in `-00002-of-00002.gguf` for Qwen4 or `-00006-of-00006.gguf` for DeepSeek-V4.1-Flash-1017.

</details>

Other GGUF models and providers are supported too. See [supported architectures and multimodal inputs](docs/models/compatibility.md).

## Further reading

- [How expert streaming works](docs/architecture/overview.md) · [Machine profiling](docs/reference/machine-profile.md)
- [Quick start and source builds](docs/getting-started/quickstart.md) · [Command reference](framework/README.md) · [Engine resources](docs/reference/engine-resources.md)
- [Project website](https://wici.ai/inferssd) · [Research blog](https://wici.ai/research) · [Documentation index](docs/README.md)

## Contributing

Have a hardware result to share or an idea for improving expert I/O, caching or batching? Read the [contribution guide](AGENTS.md) or [open an issue](https://github.com/wici-ai/inferssd/issues).

## Acknowledgments and license

InferSSD builds on [llama.cpp and ggml](https://github.com/ggml-org/llama.cpp). Thank you to their contributors and to the community adapting models for local inference.

InferSSD uses the [Apache-2.0 license](LICENSE). Bundled components retain their original licenses and notices, listed in [NOTICE](NOTICE). Model weights remain subject to their publishers’ licenses.
