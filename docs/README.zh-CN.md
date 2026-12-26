<!-- Synced with README.md. The English README is authoritative. -->
<h1 align="center">用你的固态硬盘运行 MoE 大模型</h1>

<p align="center">
  <a href="https://wici.ai">
    <img src="assets/wicissdinfer.png" width="600" alt="InferSSD">
  </a>
</p>

<p align="center">
  <a href="https://wici.ai/wici-infer#app-download"><b>下载应用</b></a> &nbsp;·&nbsp;
  <a href="https://wici.ai/inferssd"><b>官网</b></a> &nbsp;·&nbsp;
  <a href="https://wici.ai/research"><b>博客</b></a> &nbsp;·&nbsp;
  <a href="https://discord.gg/wici"><b>Discord</b></a> &nbsp;·&nbsp;
  <a href="https://join.slack.com/t/wici-ai/shared_invite/zt-4f2e7ob2s-9nUg35Phqyqt4EI6qUjw5w"><b>Slack</b></a> &nbsp;·&nbsp;
  <a href="../LICENSE">Apache-2.0</a> &nbsp;·&nbsp;
  <a href="../README.md">English</a>
</p>
<p align="center">macOS（Metal） &nbsp;·&nbsp; Windows 10/11（CUDA · Vulkan） &nbsp;·&nbsp; Linux（CUDA · ROCm · Vulkan） &nbsp;·&nbsp; FreeBSD（Vulkan）</p>

本文译自英文 README，内容以[英文版](../README.md)为准。

**运行比内存或显存还大的模型。** InferSSD 基于 [llama.cpp](https://github.com/ggml-org/llama.cpp)，从固态硬盘运行大型混合专家（MoE）模型。它使用标准 GGUF 文件，提供浏览器聊天界面和 OpenAI 兼容的 API。

## 模型

测试过的模型及其 GGUF 文件提供方：

<table>
<thead>
<tr><th width="290" align="left">模型</th><th width="105" align="right">参数量</th><th width="105" align="right">激活参数</th><th width="338" align="left">GGUF 提供方</th></tr>
</thead>
<tbody>
<tr><td>Gemma 4 E4B</td><td align="right">7.5B</td><td align="right">–</td><td><a href="https://huggingface.co/google/gemma-4-E4B-it-qat-q4_0-gguf">Google</a></td></tr>
<tr><td>Inkling-2-Mini</td><td align="right">26B</td><td align="right">3.4B</td><td><a href="https://huggingface.co/unsloth/Inkling-2-Mini-GGUF">Unsloth</a> · <a href="https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF">ISTA-DASLab</a></td></tr>
<tr><td>Muse-Glimmer-1.5-30B</td><td align="right">30B</td><td align="right">–</td><td><a href="https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF">Meta</a> · <a href="https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF">Unsloth</a> · <a href="https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF">ISTA-DASLab</a> · <a href="https://huggingface.co/bartowski/Muse-Glimmer-1.5-30B-GGUF">Bartowski</a></td></tr>
<tr><td>Qwen3.6-35B-A3B</td><td align="right">35B</td><td align="right">3B</td><td><a href="https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF">Unsloth</a></td></tr>
<tr><td>Qwen4-35B-A3B</td><td align="right">35B</td><td align="right">3B</td><td><a href="https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF">Unsloth</a> · <a href="https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF">ISTA-DASLab</a></td></tr>
<tr><td>NemoChonk-Nano-Preview</td><td align="right">95B</td><td align="right">6.7B</td><td><a href="https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF">Unsloth</a> · <a href="https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF">ISTA-DASLab</a> · <a href="https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF">ggml-org</a></td></tr>
<tr><td>Qwen3.8-Flash-Next</td><td align="right">125B</td><td align="right">6B</td><td><a href="https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF">Unsloth</a> · <a href="https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF">ISTA-DASLab</a> · <a href="https://huggingface.co/bartowski/Qwen3.8-Flash-Next-GGUF">Bartowski</a></td></tr>
<tr><td>Hy4.1-flash</td><td align="right">220B</td><td align="right">12B</td><td><a href="https://huggingface.co/AngelSlim/Hy4.1-flash-GGUF">AngelSlim</a></td></tr>
<tr><td>GLM-5.3-Flash</td><td align="right">320B</td><td align="right">18B</td><td><a href="https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF">Unsloth</a></td></tr>
<tr><td>NemoChonk-Flash-Preview</td><td align="right">422B</td><td align="right">24B</td><td><a href="https://huggingface.co/ggml-org/NemoChonk-Flash-422B-A24B-Preview-GGUF">ggml-org</a></td></tr>
<tr><td>DeepSeek-V4.1-Flash-1017</td><td align="right">763B</td><td align="right">8–16B</td><td><a href="https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF">Unsloth</a> · <a href="https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF">ISTA-DASLab</a> · <a href="https://huggingface.co/mrfakename/DeepSeek-V4.1-Flash-1017-GGUF">mrfakename</a></td></tr>
<tr><td>DeepSeek-V4.1-Flash-1214</td><td align="right">763B</td><td align="right">8–16B</td><td><a href="https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF">Unsloth</a> · <a href="https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF">ISTA-DASLab</a> · <a href="https://huggingface.co/ggml-org/DeepSeek-V4.1-Flash-1214-GGUF">ggml-org</a> · <a href="https://huggingface.co/mrfakename/DeepSeek-V4.1-Flash-1214-GGUF">mrfakename</a></td></tr>
<tr><td>Muse-Spark-Open</td><td align="right">816B</td><td align="right">42B</td><td><a href="https://huggingface.co/unsloth/Muse-Spark-Open-816B-A42B-GGUF">Unsloth</a></td></tr>
<tr><td>Ergo</td><td align="right">1.1T</td><td align="right">55B</td><td><a href="https://huggingface.co/ggml-org/Ergo-GGUF">ggml-org</a></td></tr>
</tbody>
</table>

Qwen4 和 Qwen3.8 的参数量不含 n-gram 嵌入表（分别为 20B 和 51B 参数）和多词元预测头。

支持的全部架构见[支持的模型](models/compatibility.md)。

## 性能

[最新版本的发布页](https://github.com/wici-ai/inferssd/releases/latest)按模型和测试机器列出了预填充和解码速度。要测量自己的机器，请使用[评测工具](../scripts/bench/README.md)，各项指标的定义见[评测方法](benchmarks/methodology.md)。

## 开始使用

**桌面应用。** [WiCi Infer](https://wici.ai/wici-infer) 是基于 InferSSD 的免费应用，支持 macOS（Apple 芯片）和 Windows（x64）。它会安装引擎、下载模型并提供聊天界面，不需要使用终端。[下载 macOS 版](https://appapi.wici.ai/versioning/wici-infer/redirect/macos-latest) · [下载 Windows 版](https://appapi.wici.ai/versioning/wici-infer/redirect/windows-latest)

**命令行。** 在 macOS 或 Linux 上：

```sh
curl -fsSL https://github.com/wici-ai/inferssd/releases/latest/download/install.sh | sh
```

在 Windows 的 PowerShell 中：

```powershell
irm https://github.com/wici-ai/inferssd/releases/latest/download/install.ps1 | iex
```

在 macOS 15 或更高版本（Apple 芯片）以及 Windows 10 或 11（x64）上，安装程序会下载该版本预编译的 [macOS](getting-started/macos-package.md) 或 [Windows](getting-started/windows-package.md) 包，不需要开发工具。Windows 包支持 CUDA 和 Vulkan，ROCm 正在开发中。在 Linux 上，它会针对机器的 CPU 和 GPU 从源码编译该版本，大约需要 2 到 12 分钟，需要 Git、Python 3.9 或更高版本、C/C++ 编译器、带 cgroup v2 的 systemd，以及与 GPU 对应的 CUDA 工具包或 ROCm HIP SDK。安装程序在独立环境中工作，不使用 `sudo`。如果它打印了 PATH 说明，请按说明操作。在带 NVIDIA GPU 的 Linux 上，也可以用该版本的 [Docker 镜像](getting-started/docker.md)，不需要编译。在 FreeBSD 上请直接运行 `inferssd-server`，`inferssd` 启动器不支持该系统。

然后启动模型：

```sh
# 在终端里聊天
inferssd cli -hf mrfakename/DeepSeek-V4.1-Flash-1017-GGUF

# 或者启动网页界面和 OpenAI 兼容的 API，地址是 http://127.0.0.1:8080
inferssd serve -hf mrfakename/DeepSeek-V4.1-Flash-1017-GGUF
```

`-hf` 可以下载并运行 `mrfakename/DeepSeek-V4.1-Flash-1017-GGUF`（Q8_0）、`unsloth/Muse-Spark-Open-816B-A42B-GGUF`（UD-Q4_K_XL）、`AngelSlim/Hy4.1-flash-GGUF`（Q4_K_M）、`unsloth/Qwen3.6-35B-A3B-GGUF`（UD-Q4_K_XL）、`bartowski/Qwen3.8-Flash-Next-GGUF`（IQ4_XS）、`unsloth/Qwen4-35B-A3B-GGUF`（UD-Q4_K_M）、`meta-models/Muse-Glimmer-1.5-30B-GGUF`（INT4-Q4_K）和 `google/gemma-4-E4B-it-qat-q4_0-gguf`。

用 `-m` 加载[模型](#模型)时，请将同一量化版本的所有分片下载到同一文件夹，并指定第一个分片。对于 ISTA-DASLab 提供的 Qwen4 和 DeepSeek，请按提供方的说明处理共享嵌入文件（使用 `--ple` 指定，或在需要时链接或复制为最后一个分片，文件名以 `-00002-of-00002.gguf`（Qwen4）或 `-00006-of-00006.gguf`（DeepSeek-V4.1-Flash-1017）结尾）。

以 Unsloth 的 DeepSeek UD-IQ1_S 为例：

```sh
hf download unsloth/DeepSeek-V4.1-Flash-1017-GGUF --include "UD-IQ1_S/*" --local-dir ~/models/deepseek
inferssd serve -m ~/models/deepseek/UD-IQ1_S/DeepSeek-V4.1-Flash-1017-UD-IQ1_S-00001-of-00005.gguf
```

使用 `serve` 时，在浏览器中打开 `http://127.0.0.1:8080`，或者让任何 OpenAI 兼容的客户端连接 `http://127.0.0.1:8080/v1`。加上 `--host 0.0.0.0` 可以让局域网中的其他设备访问；API 没有身份验证，任何能访问这个端口的人都可以使用它。

第一次用 `-hf` 运行时，会把模型文件下载到 `~/.local/share/inferssd/models`（Windows 上是 `%LOCALAPPDATA%\inferssd\models`），并测量你的机器。用 `--model-dir /path/on/ssd` 选择硬盘。内存不需要设置，InferSSD 会使用当前可用的内存。按 **Ctrl+C** 停止，聊天时也可以输入 `/exit`。

升级和卸载方法见[快速开始](getting-started/quickstart.md#one-command-installation)。

## 延伸阅读

- [文档总览](README.md)
- [工作原理](architecture/overview.md)
- [评测方法与历史归档](benchmarks/methodology.md)
- [快速开始](getting-started/quickstart.md)
- [支持的模型](models/compatibility.md)
- [版本和引擎资源](reference/engine-resources.md)

## 参与贡献

欢迎贡献，包括硬件测试结果，以及专家 I/O、缓存和批处理方面的改进。详见[工程与贡献指南](../AGENTS.md)。

## 致谢和许可证

InferSSD 基于 [llama.cpp 和 ggml](https://github.com/ggml-org/llama.cpp) 构建，感谢它们的贡献者和模型适配社区。

InferSSD 采用 [Apache-2.0](../LICENSE) 许可证。内置的 llama.cpp/ggml 和其他第三方组件保留各自的许可证和声明，见 [NOTICE](../NOTICE)。模型权重仍受发布者的许可证约束。
