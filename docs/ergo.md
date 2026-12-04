<!-- SPDX-License-Identifier: Apache-2.0 -->
# Amazon Ergo

InferSSD's bundled engine reads `ergo` GGUF weights. Use `inferssd serve` or `inferssd cli` with a compatible local Ergo GGUF or a Hub repository that publishes one. The engine measures the available memory at launch and streams weights that exceed its fit budget. [llama.cpp Ergo backport source](https://github.com/ggml-org/llama.cpp/pull/33485)

Amazon publishes the original model as 65 Hugging Face safetensors shards with MXFP4 routed experts and BF16 weights. Use the backported converter to create GGUF before launching those weights. The source tensor data totals about 626 GB. Plan for about 1.25 TB of space if the source and GGUF will share a disk, plus working space. Keep all converted GGUF shards together on a local SSD and pass the first shard as `-m`. [Amazon Ergo checkpoint](https://huggingface.co/Amazon-FMR/Ergo)

## Use a published GGUF

Firworks publishes a nine-shard community IQ2_S GGUF totaling 361.23 GB. To use that quantization, download all nine shards from the same revision into one directory and pass the first shard to the managed CLI. [Firworks Ergo IQ2_S](https://huggingface.co/Firworks/Ergo-IQ2_S-GGUF/tree/d9f5050821b1be00fac006edf8cb0619db8960b4)

```sh
inferssd cli -m /ssd/Ergo-IQ2_S-00001-of-00009.gguf --context 256 --no-mmproj \
  -p "The capital of France is" -n 4
```

Native conversion uses the GGUF tensor names from merged upstream commit `9b4a75c47316f83f3d14ab8ac1189d9f459b7c26`. The loader also accepts the earlier shared-expert normalization name used by existing conversions.

The llama.cpp team also publishes a seven-shard MXFP4 GGUF totaling 621.97 GB. To run that precision directly, download the complete set and pass its first shard to InferSSD. [Published Ergo MXFP4](https://huggingface.co/ggml-org/Ergo-GGUF/tree/ca71aedd45c61c8e1348ba5e03140a8a8f882b02)

```sh
hf download ggml-org/Ergo-GGUF --revision ca71aedd45c61c8e1348ba5e03140a8a8f882b02 --include 'Ergo-MXFP4-*.gguf' --local-dir /ssd/ergo-mxfp4
inferssd cli -m /ssd/ergo-mxfp4/Ergo-MXFP4-00001-of-00007.gguf --context 256 --no-mmproj -p "The capital of France is" -n 4
```

## Prepare the converter

From the InferSSD checkout, install the bundled converter's dependencies in a Python virtual environment.

```sh
python -m pip install -r engine/requirements/requirements-convert_hf_to_gguf.txt
```

Use the path to a complete Amazon Ergo snapshot and an empty output directory on a local SSD. With default lazy loading, the bundled `convert_hf_to_gguf.py` reads large local tensors in slices. It preserves MXFP4 routed experts, uses BF16 for eligible matrices with `--outtype bf16`, and keeps F32 where required. Add `--dry-run` to print the planned GGUF shard sizes before writing. If conversion is interrupted, restart in an empty output directory and use only the completed shard set.

```sh
mkdir -p /ssd/Ergo-GGUF
python engine/convert_hf_to_gguf.py /path/to/Ergo --outtype bf16 --split-max-size 16G \
  --outfile /ssd/Ergo-GGUF/Ergo.gguf --torch-threads 2
inferssd serve -m /ssd/Ergo-GGUF/Ergo-00001-of-00045.gguf --context 2048 --no-mmproj
```

On Windows, run the same conversion from the InferSSD checkout in PowerShell. Use the drive and snapshot paths on your machine.

```powershell
New-Item -ItemType Directory 'D:\models\Ergo-GGUF'
& .\.venv\Scripts\python.exe engine\convert_hf_to_gguf.py 'D:\models\Ergo' --outtype bf16 --split-max-size 16G --outfile 'D:\models\Ergo-GGUF\Ergo.gguf' --torch-threads 2
inferssd.exe serve -m 'D:\models\Ergo-GGUF\Ergo-00001-of-00045.gguf' --context 2048 --no-mmproj
```

The plan for revision `5700ec7df58ec686f71aff5705e640c03aa530f9` produces 45 shards totaling about 622 GB. Use the first shard path reported by your own conversion. Full-size Ergo throughput depends on CPU throughput and the effective SSD read rate. The attention, shared and eight routed experts per token, and output projections together require tens of gigabytes of weights if absent from cache. Context, activation and weight memory have separate allocations. [Amazon Ergo revision](https://huggingface.co/Amazon-FMR/Ergo/tree/5700ec7df58ec686f71aff5705e640c03aa530f9)

For a short command-line check, use the managed CLI so the model facts drive
placement. The underlying server logs `InferSSD native SSD weights` when it
uses the direct weight path.

```sh
inferssd cli -m /ssd/Ergo-GGUF/Ergo-00001-of-00045.gguf --context 256 --no-mmproj \
  -p "What is the capital of France?" -n 4
```

## Validate on Windows or macOS

The synthetic fixture covers four layers with local and global attention, a dense feed-forward block, shared experts, and MXFP4 routed experts. Generate its indexed Safetensors shards and convert them with the bundled tools. Use the `.exe` binaries on Windows.

```sh
python tests/integration/fixtures/make-ergo-fixture.py ergo-hf-fixture --shards 3
python engine/convert_hf_to_gguf.py ergo-hf-fixture --outtype bf16 --outfile ergo-fixture.gguf
python tests/integration/llama-ssd-ergo.py /path/to/installed/bin/inferssd-server ergo-fixture.gguf ergo-evidence --inferssd /path/to/installed/bin/inferssd
```

The test compares greedy token IDs and reported token probabilities across resident CPU inference, direct SSD reads with a 2 MiB weight budget, and the installed launcher using the same explicit budget. It records native read telemetry and peak weight allocation in `ergo-evidence/result.json`. Use the full checkpoint and the [device benchmark](../tests/integration/llama-ssd-device.py) to verify automatic SSD selection on a machine with less RAM than the model.
