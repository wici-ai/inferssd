<!-- SPDX-License-Identifier: Apache-2.0 -->
# Amazon Ergo

InferSSD's bundled engine reads `ergo` GGUF weights. Use `inferssd serve` or `inferssd cli` with a compatible local Ergo GGUF or a Hub repository that publishes one. On Windows x64 and Apple Silicon, the shared launch strategy assigns an SSD budget when the engine's tensor facts exceed available weight memory. [llama.cpp Ergo backport source](https://github.com/ggml-org/llama.cpp/pull/33485)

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

Use the path to a complete Amazon Ergo snapshot and choose an output path on a local SSD. The bundled `convert_hf_to_gguf.py` reads large local MXFP4 Ergo tensors in slices. It preserves MXFP4 routed experts, uses BF16 for eligible matrices with `--outtype bf16`, and keeps F32 where required. The resumable command below uses the same model and writer and resumes at the last completed shard. Keep the hidden `.Ergo.gguf.streaming` directory next to the output shards for the resume records and SHA-256 digests. Add `--plan` to print the shard sizes without writing GGUF files. The resumable command keeps 16 GiB of free disk space by default.

```sh
python engine/convert_ergo_streaming.py /path/to/Ergo --outfile /ssd/Ergo.gguf
inferssd serve -m /ssd/Ergo-00001-of-00045.gguf --context 2048 --no-mmproj
```

On Windows, run the same conversion from the InferSSD checkout in PowerShell. Use the drive and snapshot paths on your machine.

```powershell
& .\.venv\Scripts\python.exe engine\convert_ergo_streaming.py G:\inferqa\ergo\official-source --outfile G:\inferqa\ergo\official-gguf\Ergo.gguf --threads 2
inferssd.exe serve -m G:\inferqa\ergo\official-gguf\Ergo-00001-of-00045.gguf --context 2048 --no-mmproj
```

The plan for revision `5700ec7df58ec686f71aff5705e640c03aa530f9` produces 45 shards totaling about 622 GB. Use the first shard path reported by your own conversion. Full-size Ergo throughput depends on CPU throughput and the effective SSD read rate. The attention, shared and eight routed experts per token, and output projections together require tens of gigabytes of weights if absent from cache. Context, activation and weight memory have separate allocations. [Amazon Ergo revision](https://huggingface.co/Amazon-FMR/Ergo/tree/5700ec7df58ec686f71aff5705e640c03aa530f9)

For a short command-line check, use the managed CLI so the model facts drive
placement. The underlying server logs `InferSSD native SSD weights` when it
uses the direct weight path.

```sh
inferssd cli -m /ssd/Ergo-00001-of-00045.gguf --context 256 --no-mmproj \
  -p "What is the capital of France?" -n 4
```

## Speculative decoding

Amazon publishes the DSpark draft as a separate 6.48 GB safetensors file. It uses the target model's tokenizer. From the InferSSD checkout, use the converter environment prepared above and download the base tokenizer files plus the draft. The same commands work in PowerShell and a POSIX shell. [Amazon draft weights](https://huggingface.co/Amazon-FMR/Ergo-dspark/tree/dd6ea892381880c614a3b6167efb37ebd6dc781f) · [Amazon base tokenizer](https://huggingface.co/Amazon-FMR/Ergo/tree/5700ec7df58ec686f71aff5705e640c03aa530f9)

```sh
hf download Amazon-FMR/Ergo config.json tokenizer.model tokenizer.json tokenizer_config.json chat_template.jinja --revision 5700ec7df58ec686f71aff5705e640c03aa530f9 --local-dir ergo-tokenizer
hf download Amazon-FMR/Ergo-dspark config.json model.safetensors --revision dd6ea892381880c614a3b6167efb37ebd6dc781f --local-dir ergo-draft
python engine/convert_hf_to_gguf.py ergo-draft --target-model-dir ergo-tokenizer --outtype bf16 --outfile Ergo-DSpark-BF16.gguf
inferssd serve -m ergo-mxfp4/Ergo-MXFP4-00001-of-00007.gguf --model-draft Ergo-DSpark-BF16.gguf --context 2048 --no-mmproj
```

Pass the first shard of your local target GGUF to `-m`. The managed launcher selects DSpark from the draft metadata. Keep `tokenizer.json` with the other base files so the converter records the trained end-of-sequence ID 248. A reduced draft converted with the original vocabulary reproduced all 262,144 tokenizer entries. Native resident and SSD verification produced the same greedy tokens as ordinary generation on a four-block test target. Full-model draft acceptance and throughput remain unmeasured. The Magnitude draft at `ff901c44` omits the vocabulary required by the loader.

## Validate on Windows or macOS

The synthetic fixture covers four layers with local and global attention, a dense feed-forward block, shared experts, and MXFP4 routed experts. Generate and convert it with the bundled tools. Use the `.exe` binaries on Windows.

```sh
python tests/integration/fixtures/make-ergo-fixture.py ergo-hf-fixture
python engine/convert_hf_to_gguf.py ergo-hf-fixture --outtype auto --outfile ergo-fixture.gguf
python tests/integration/llama-ssd-ergo.py /path/to/installed/bin/inferssd-server ergo-fixture.gguf ergo-evidence --inferssd /path/to/installed/bin/inferssd
```

The test compares greedy token IDs and reported token probabilities across resident CPU inference, direct SSD reads with a 2 MiB weight budget, and the installed launcher using the same explicit budget. It records native read telemetry and peak weight allocation in `ergo-evidence/result.json`. Use the full checkpoint and the [device benchmark](../tests/integration/llama-ssd-device.py) to verify automatic SSD selection on a machine with less RAM than the model.
