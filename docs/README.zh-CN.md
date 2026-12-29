<!-- Synced with README.md. The English README is authoritative. -->
<p>
  <a href="https://wici.ai/inferssd">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/wicissdinfer-dark.png">
      <img src="assets/wicissdinfer.png" width="245" alt="InferSSD">
    </picture>
  </a>
</p>

# 用 SSD 运行大型 MoE 模型

**InferSSD** 是一款本地推理引擎。它按需读取 GGUF 文件中的专家权重，即使内存或显存装不下整个模型，也能在本地运行。你可以在浏览器或终端里聊天，也能接入 Codex 和 Claude Code。

<p>
  <a href="https://github.com/wici-ai/inferssd/releases/latest"><img src="assets/readme/overview/releases.svg" alt="最新版本"></a>
  <a href="../LICENSE"><img src="assets/readme/overview/license.svg" alt="Apache-2.0"></a>
  <a href="https://discord.gg/wici"><img src="assets/readme/overview/discord.svg" alt="Discord"></a>
  <a href="https://join.slack.com/t/wici-ai/shared_invite/zt-4f2e7ob2s-9nUg35Phqyqt4EI6qUjw5w"><img src="assets/readme/overview/slack.svg" alt="Slack"></a>
</p>

[开始使用](#开始使用) · [API](#api) · [性能](#性能) · [模型](#模型) · [文档](README.md) · [English](../README.md)

<a href="architecture/overview.md"><img src="assets/readme/overview/expert-streaming.svg" width="100%" alt="InferSSD 按需从 SSD 读取专家权重，放入内存或显存，供 CPU 或 GPU 计算。点击查看工作原理。"></a>

## 开始使用

### 🖥️ 下载桌面应用

[WiCi Infer](https://wici.ai/wici-infer) 是基于 InferSSD 的免费桌面应用。在应用里选择并下载模型即可聊天，无需终端。

<p>
  <a href="https://appapi.wici.ai/versioning/wici-infer/redirect/macos-latest"><img src="assets/readme/overview/macos.svg" alt="下载 macOS 版 WiCi Infer（Apple 芯片）"></a>
  <a href="https://appapi.wici.ai/versioning/wici-infer/redirect/windows-latest"><img src="assets/readme/overview/windows.svg" alt="下载 Windows x64 版 WiCi Infer"></a>
</p>

### ⌨️ 从命令行安装 InferSSD

**macOS / Linux**

```sh
curl -fsSL https://github.com/wici-ai/inferssd/releases/latest/download/install.sh | sh
```

**Windows · PowerShell**

```powershell
irm https://github.com/wici-ai/inferssd/releases/latest/download/install.ps1 | iex
```

如果安装程序提示设置 `PATH`，请按提示操作。Linux 用户请先查看[系统要求](getting-started/quickstart.md#linux-requirements)。在配备 NVIDIA 显卡的 Linux 机器上也可以用 [Docker](getting-started/docker.md)。

<details>
<summary><b>系统要求和 GPU 后端</b></summary>

| 平台 | 后端 | 安装方式 |
| --- | --- | --- |
| <picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/systems/macos-dark.svg"><img src="assets/readme/systems/macos-light.svg" align="absmiddle" alt="macOS"></picture> | Metal | Apple 芯片，macOS 15 或更高版本，使用[预编译包](getting-started/macos-package.md) |
| <picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/systems/windows-dark.svg"><img src="assets/readme/systems/windows-light.svg" align="absmiddle" alt="Windows"></picture> | CUDA, Vulkan | Windows 10 或 11 x64，使用[预编译包](getting-started/windows-package.md) |
| <picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/systems/linux-dark.svg"><img src="assets/readme/systems/linux-light.svg" align="absmiddle" alt="Linux"></picture> | CUDA, ROCm, Vulkan | 本机编译，或使用 NVIDIA Docker 镜像 |
| <picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/systems/freebsd-dark.svg"><img src="assets/readme/systems/freebsd-light.svg" align="absmiddle" alt="FreeBSD"></picture> | Vulkan | 直接运行 `inferssd-server`。`inferssd` 启动器暂不支持 FreeBSD。 |

macOS 和 Windows 预编译包无需开发工具。Windows 版 ROCm 支持仍在开发中。

Linux 安装程序在独立环境中编译，通常需要 2 到 12 分钟，无需 `sudo`。请准备 Git、Python 3.9 或更高版本（含 `venv` 模块）、C/C++ 编译器和启用了 cgroup v2 的 systemd。使用 GPU 时还需安装对应的 CUDA 工具包、ROCm HIP SDK 或 Vulkan SDK。

</details>

### 🚀 运行第一个模型

下面的命令会下载 [Qwen4-35B-A3B](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q4_K_M)（`UD-Q4_K_M`，约 **35.2 GB**）。请为引擎和缓存额外预留空间。

```sh
inferssd serve -hf unsloth/Qwen4-35B-A3B-GGUF
```

服务就绪后，用浏览器打开 [http://127.0.0.1:8080](http://127.0.0.1:8080) 即可聊天。在终端按 **Ctrl+C** 停止服务。

<details>
<summary><b>终端聊天、模型存放位置和升级</b></summary>

如果习惯在终端聊天，可以改用下面的命令。输入 `/exit` 即可退出。

```sh
inferssd cli -hf unsloth/Qwen4-35B-A3B-GGUF
```

首次用 `-hf` 运行时，InferSSD 会检测硬件并自动利用可用内存。要换一块 SSD，在命令末尾加上 `--model-dir /path/on/ssd`。默认目录取决于操作系统。

- **macOS / Linux** · `~/.local/share/inferssd/models`
- **Windows** · `%LOCALAPPDATA%\inferssd\models`

升级或卸载请参阅[快速开始](getting-started/quickstart.md#one-command-installation)。

</details>

## API

保持 `inferssd serve` 运行。把客户端的基础地址设为下表中的地址，即可通过 OpenAI 或 Anthropic 兼容接口调用网页对话所用的模型。

| 客户端 | 兼容接口 | 基础地址 |
| --- | --- | --- |
| Codex | OpenAI | `http://127.0.0.1:8080/v1` |
| Claude Code | Anthropic | `http://127.0.0.1:8080` |

**用 curl 发起对话**

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"什么是 SSD？"}],"max_tokens":64}'
```

<details>
<summary><b>Windows PowerShell 示例</b></summary>

```powershell
$body = '{"messages":[{"role":"user","content":"What is an SSD?"}],"max_tokens":64}'
Invoke-RestMethod http://127.0.0.1:8080/v1/chat/completions `
  -Method Post -ContentType 'application/json' -Body $body
```

</details>

> **网络访问提醒**　API 默认没有身份验证。只有在可信网络中才建议加上 `--host 0.0.0.0`，任何能访问该端口的人都可以调用模型。

## 性能

下表列出 [InferSSD 261225.846](https://github.com/wici-ai/inferssd/releases/tag/261225.846#performance) 实测的**解码速度（token/s）**。

| 测试设备 | 内存配置 | Qwen4-35B-A3B | DeepSeek-V4.1-Flash-1214 |
| --- | --- | ---: | ---: |
| Core Ultra 5 325 | 32 GB 共享内存 | 19.70 | — |
| RTX 5060 Ti | 8 GB 内存 + 16 GB 显存 | 102.49 | — |
| RTX 5090 Laptop | 16 GB 内存 + 24 GB 显存 | 115.47 | 6.67 |
| MacBook Pro M5 Max | 48 GB 统一内存 | 121.14 | 16.64 |
| RTX 5090 | 32 GB 内存 + 32 GB 显存 | 173.64 | 20.96 |

测试采用 ISTA-DASLab 的 Qwen4 `IQ3_XXS` 和 DeepSeek（763B）`IQ1_M`。[快速开始示例](#开始使用)用的是另一种 Qwen4 量化版本。横线表示该版本未公布对应结果。

每次测试使用 4K 输入档，生成 256 个 token，按第 129 到 256 个输出 token 计算解码速度。

[最新实测](https://github.com/wici-ai/inferssd/releases/latest) · [测试自己的机器](../scripts/bench/README.md) · [评测方法与历史归档](benchmarks/methodology.md)

## 模型

混合专家（MoE）模型每生成一个 token，只会用到部分参数。下图对比了已测试模型的总参数量和每个 token 激活的参数量。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/models/chart-zh-CN-dark.svg">
  <img src="assets/readme/models/chart-zh-CN-light.svg" width="838" alt="各测试模型的标称参数量和每个词元激活的参数量">
</picture>

<details>
<summary><b>推荐的 GGUF 下载</b></summary>

<!-- After editing this list, run scripts/dev/readme-images.py to redraw the chart. -->

- **Ergo**（1.1T，激活 55B）：[ggml-org](https://huggingface.co/ggml-org/Ergo-GGUF)
- **Muse-Spark-Open**（816B，激活 42B）：[Unsloth](https://huggingface.co/unsloth/Muse-Spark-Open-816B-A42B-GGUF)
- **DeepSeek-V4.1-Flash-1017**（763B，激活 8–16B）：[Unsloth](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) · [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF)
- **DeepSeek-V4.1-Flash-1214**（763B，激活 8–16B）：[Unsloth](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) · [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) · [ggml-org](https://huggingface.co/ggml-org/DeepSeek-V4.1-Flash-1214-GGUF)
- **NemoChonk-Flash-Preview**（422B，激活 24B）：[ggml-org](https://huggingface.co/ggml-org/NemoChonk-Flash-422B-A24B-Preview-GGUF)
- **GLM-5.3-Flash**（320B，激活 18B）：[Unsloth](https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF)
- **Hy4.1-flash**（220B，激活 12B）：[AngelSlim](https://huggingface.co/AngelSlim/Hy4.1-flash-GGUF)
- **Qwen3.8-Flash-Next**（125B，激活 6B）：[Unsloth](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) · [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)
- **NemoChonk-Nano-Preview**（95B，激活 6.7B）：[Unsloth](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) · [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) · [ggml-org](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF)
- **Qwen3.6-35B-A3B**（35B，激活 3B）：[Unsloth](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF)
- **Qwen4-35B-A3B**（35B，激活 3B）：[Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)
- **Muse-Glimmer-1.5-30B**（30B）：[Meta](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) · [Unsloth](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) · [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF)
- **Inkling-2-Mini**（26B，激活 3.4B）：[Unsloth](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) · [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF)
- **Gemma 4 E4B**（7.5B）：[Google](https://huggingface.co/google/gemma-4-E4B-it-qat-q4_0-gguf)

</details>

<details>
<summary><b>用 <code>-hf</code> 选择 Hugging Face 仓库或量化版本</b></summary>

[下载目录](../framework/src/inferssd/app/catalog.py)为以下仓库指定了经过测试的默认量化版本。也可以用 `-hf owner/name:quantization` 自行选择。

| 仓库 | 默认量化 |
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
<summary><b>用 <code>-m</code> 加载本地 GGUF 文件</b></summary>

把同一量化版本的所有分片放在同一目录，用 `-m` 指定第一个分片。下面以 [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) 下载 Unsloth 的 DeepSeek UD-IQ1_S 为例。

```sh
hf download unsloth/DeepSeek-V4.1-Flash-1017-GGUF --include "UD-IQ1_S/*" --local-dir ~/models/deepseek
inferssd serve -m ~/models/deepseek/UD-IQ1_S/DeepSeek-V4.1-Flash-1017-UD-IQ1_S-00001-of-00005.gguf
```

对于 ISTA-DASLab 的 Qwen4 和 DeepSeek，请按提供方说明处理共享嵌入文件。可以用 `--ple` 指定文件，或按要求将文件链接或复制为最后一个分片。Qwen4 的文件名以 `-00002-of-00002.gguf` 结尾，DeepSeek-V4.1-Flash-1017 以 `-00006-of-00006.gguf` 结尾。

</details>

InferSSD 还支持其他模型和提供方的 GGUF 文件。详见[支持的架构与多模态输入](models/compatibility.md)。

## 延伸阅读

- [专家权重如何按需读取](architecture/overview.md) · [硬件检测](reference/machine-profile.md)
- [快速开始与源码编译](getting-started/quickstart.md) · [命令行参考](../framework/README.md) · [引擎资源](reference/engine-resources.md)
- [项目官网](https://wici.ai/inferssd) · [技术博客](https://wici.ai/research) · [文档总览](README.md)

## 参与贡献

欢迎分享硬件测试结果，或改进专家权重的读取、缓存和批处理。请阅读[工程与贡献指南](../AGENTS.md)，也可以[提交问题](https://github.com/wici-ai/inferssd/issues)。

## 致谢和许可证

InferSSD 基于 [llama.cpp 和 ggml](https://github.com/ggml-org/llama.cpp) 构建。感谢这两个项目的贡献者和参与模型适配的社区成员。

InferSSD 采用 [Apache-2.0 许可证](../LICENSE)。内置的第三方组件保留各自的许可证和声明，详见 [NOTICE](../NOTICE)。模型权重受各自发布者的许可证约束。

本文译自[英文 README](../README.md)，内容以英文版为准。
