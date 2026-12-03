<!-- SPDX-License-Identifier: Apache-2.0 -->
# Supported models

## Choosing a model

| InferSSD entry point | Supported models |
| --- | --- |
| Download with `inferssd cli -hf` or `inferssd serve -hf` | Accepts repositories publishing a natively supported GGUF. Supply `owner/repo:quantization` or choose an exact repository path with `--hf-file`. The [catalog](../framework/src/inferssd/app/catalog.py) selects tested defaults for DeepSeek-V4.1-Flash-1017, Muse-Spark-Open, Qwen3.6-35B-A3B, Qwen3.8 Flash Next and Gemma 4 E4B. |
| Stream routed MoE experts from SSD | Amazon Ergo (`ergo`), DeepSeek-V4.1 (`deepseek41`), Muse Spark (`muse-spark`), Qwen3.6-35B-A3B (`qwen35moe`), Qwen3.8 Flash Next (`qwen4exp`) and Kimi K3 text (`kimi-k3`). The executor accepts model-specific expert layouts and quantizations. Ergo uses separate up and down weights, squared ReLU, and a per-expert output norm. SwiGLU models use separate gate, up and down weights. The linked adapter lists every supported routing layout. [SSD expert adapters](../engine/src/ssd/model-adapter.cpp) |
| Open any natively supported local GGUF with `inferssd cli -m` or `inferssd serve -m` | For a split GGUF, pass the first shard. A model can run without a model profile. Windows and macOS stream weights if the remaining weights exceed the available budget. GPU-resident weights stay on the GPU. The engine uses its existing device transport where available, and CPU operators read file-backed operands in bounded tiles. Supported routed experts keep their dedicated SSD executor. [Launcher rules](../framework/src/inferssd/launch/typed.py) |

## Native GGUF model families

Look up the GGUF header's `general.architecture` in the table. These IDs have a parameter loader, tensor loader and model graph in InferSSD. Support applies to the tensor layout, quantization and task implemented by that graph. For example, a BERT embedding model uses the encoder path and a LLaDA model uses the diffusion path. [InferSSD GGUF names](../engine/src/llama-arch.cpp) · [Native model dispatch](../engine/src/llama-model.cpp)

The original family comparison used InferSSD [`c4dcdb2`](https://github.com/wici-ai/inferssd/tree/c4dcdb24f7bd930cee605977f360632d98f5b11b) and llama.cpp [`08dc1ce`](https://github.com/ggml-org/llama.cpp/blob/08dc1cea9e96f2f6fab5ba0dcb29d5f2b802090d/src/llama-model.cpp#L44-L415). The upstream [model-family list](https://github.com/ggml-org/llama.cpp/blob/f42e29fdf199481effd31f281bf095ec6067757b/README.md#text-only) gives familiar checkpoint names. Llama 3 and Mistral 7B, for example, both use `llama`.

| Model family | Supported GGUF architecture IDs |
| --- | --- |
| Llama 1–4, Mistral 7B, Mixtral, Mistral 3/4. Llama and Mistral derivatives include Chinese LLaMA/Alpaca, Koala, Vigogne, GritLM 7B/8x7B and Bielik 11B v2.3. | `llama`, `llama4`, `mistral3`, `mistral4` |
| Qwen, Qwen2/2.5, Qwen3, Qwen3-Next, Qwen3.5 and later Qwen variants using these IDs | `qwen`, `qwen2`, `qwen2moe`, `qwen2vl`, `qwen3`, `qwen3moe`, `qwen3next`, `qwen3vl`, `qwen3vlmoe`, `qwen35`, `qwen35moe`, `qwen4exp` |
| Diffuspace CloVer 35B-A3B Preview | `clover_moe` for autoregressive text generation ([GGUF prepared for current llama.cpp](https://huggingface.co/maternion/Clover-35B-A3B-Preview-GGUF/tree/e30bdb38a657bd4909b97d4e32453f37bf490414)) |
| Aleph Alpha Kolibri 1 | `kolibri1` for the original Kolibri 1 checkpoint ([publisher checkpoint](https://huggingface.co/Aleph-Alpha/Kolibri-1)). Kolibri 1.1 uses a newer shared-KV and sparse-attention layout and is rejected during model loading. |
| Paradigma Limite-1B-Violetto | `limite` for text generation with the original sliding-window attention and depth-dependent mixing ([pinned GGUF](https://huggingface.co/mradermacher/limite-1b-violetto-GGUF/tree/aadad2620806b669ea81ac50f67749aacaed6d04)) |
| Tencent Hy-MT2, Hy-MT3 and Hy-Memory 30B-A3B | `hy_v3` for native text generation with dense leading blocks and routed experts. HY V3 NextN draft heads still require a native graph port. [Hy-MT2 GGUF](https://huggingface.co/tencent/Hy-MT2-30B-A3B-GGUF/tree/97f607ae45b008a6f46c9c7109bf1ab2dd4c5a43) · [Hy-MT3 GGUF](https://huggingface.co/tencent/Hy-MT3-30B-A3B-GGUF/tree/f42e8581c94e4d1b2259d6171fa199a7fae56edd) |
| DeepSeek, GigaChat-20B-A3B, DeepSeek-V2/V3 and R1 GGUFs using the V2 graph, DeepSeek-OCR, DeepSeek-V4.1 | `deepseek`, `deepseek2`, `deepseek2-ocr`, `deepseek41` |
| Z.ai GLM-5.3-Flash | `glm5-next` uses gated delta attention, pooled sparse attention and routed SSD experts. Two trained layers matched upstream on six greedy selections. Full-checkpoint validation covers the 45-layer tensor layout. |
| DeepSeek V4 | `deepseek4` uses compressed attention and native SSD experts for text. A 43-layer public checkpoint passed tensor-layout checks. Small mixed-quantization controls produced the same generated tokens as upstream. |
| Ling3-VL image input | `ling3vl` uses the shared native vision transformer and its per-patch merger. A trained projector slice produced identical embeddings with resident weights and 2 MiB SSD staging. |
| Granite 4 Vision | `granite4_vision` uses the native vision and SSD paths. The complete F16 projector returned identical resident and SSD embeddings on three images. Relative L2 difference from the upstream CPU reference was below 0.70%. |
| SenseNova U1 | `sensenova_u1` for native text and image understanding. The complete F16 projector matched between resident and SSD placement. The full IQ1_S release showed differences from upstream on image responses. |
| Metis 1.6 and Raon-1 mini | `metis16` and `raon1`. Trained model slices produced matching output tokens with resident weights and 2 MiB SSD staging on macOS and Windows. |
| Gemma 4 Assistant | `gemma4-assistant` for speculative decoding with a compatible Gemma 4 target. The sidecar reads the target’s full and sliding-window KV caches. The published E2B assistant was exercised with a trained target slice. |
| DFlash and EAGLE-3 speculative decoding | `dflash` and `eagle3`. Use a compatible draft and target pair. Regular DFlash and EAGLE-3 were tested with small Qwen targets. DFlash2, DSpark and LiLiCorr require separate runtime implementations. |
| Amazon Ergo | `ergo` ([conversion and inference](ergo.md)) |
| Recursive Superintelligence Flint | `flint` ([GGUF checkpoint](https://huggingface.co/unsloth/flint-GGUF/tree/20468edfc38ab43d6914cc88b08cbecb05d0fc62)) |
| Talkie 1930 | `talkie` ([GGUF checkpoint](https://huggingface.co/mradermacher/talkie-1930-13b-it-hf-i1-GGUF/tree/300e21c00da3c792adea0fd38ac5fe4219195b0b)) |
| Domyn Edge Teacher IF | `domynedge` ([publisher checkpoint](https://huggingface.co/domyn/Domyn-Edge-Teacher-IF)) |
| Microsoft Maion Coder | `maion-coder` ([publisher GGUF reference](https://github.com/ggml-org/llama.cpp/pull/29778#issuecomment-5408597976)) |
| XHToken Spark-X2.5 | `spark2_5` ([publisher GGUF](https://huggingface.co/XHToken/Spark-X2.5-1.7B-GGUF/tree/1f7fa33b1245c14730da39e125714ad3a327901b)) |
| Gemma 1–4, Gemma 3n | `gemma`, `gemma2`, `gemma3`, `gemma3n`, `gemma4` |
| Kimi Linear, Kimi K3 (text), Muse Spark, MiniMax M2, MiMo, Step | `kimi-linear`, `kimi-k3`, `muse-spark`, `minimax-m2`, `mimo2`, `step35` |
| IFM K2 Horizon | `k2-horizon` ([publisher GGUF](https://huggingface.co/IFM/K2-Horizon-0.9B-GGUF)) |
| DeepGrove Maple | `maple`, including the ternary `TQ1_0` routed experts in the [publisher GGUF](https://huggingface.co/deepgrove/maple-preview-GGUF/tree/f5466f918e0c50cdb9d4d47a6f35813509a42a30) |
| ChatGLM, GLM-4, GLM with DSA, Hunyuan, Baichuan, InternLM2 | `chatglm`, `glm4`, `glm4moe`, `glm-dsa`, `hunyuan-dense`, `hunyuan-moe`, `hunyuan_vl`, `baichuan`, `internlm2` |
| Bailing (Ling/Ring), ERNIE, EXAONE, MiniCPM, PLaMo | `bailingmoe`, `bailingmoe2`, `ernie4_5`, `ernie4_5-moe`, `exaone`, `exaone4`, `exaone-moe`, `minicpm`, `minicpm3`, `plamo`, `plamo2`, `plamo3` |
| GPT-2, GPT-NeoX/Pythia, gpt-oss, Falcon, BLOOM (including Poro 34B), MPT, Phi | `gpt2`, `gptneox`, `gpt-oss`, `falcon`, `falcon-h1`, `bloom`, `mpt`, `phi2`, `phi3`, `phimoe` |
| Command R, Cohere, Granite, Nemotron, OLMo | `command-r`, `cohere2`, `granite`, `granitemoe`, `granitehybrid`, `nemotron`, `nemotron_h`, `nemotron_h_moe`, `olmo`, `olmo2`, `olmoe` |
| IBM Granite Switch 4.1 | `graniteswitch` (text generation with embedded adapters) |
| IBM Granite 4.1 and Granite Vision 4.1 text backbone | `granite_swa` (dense or routed experts) |
| Cohere North Mini and Command A+ | `cohere2moe` with optional `cohere2v` projector |
| IBM Granite Swash | `granite_swa` (dense and mixture-of-experts text generation) |
| Mamba, Jamba, LFM2, RWKV | `mamba`, `mamba2`, `jamba`, `lfm2`, `lfm2moe`, `rwkv6`, `rwkv6qwen2`, `rwkv7`, `arwkv7` |
| LiquidAI LFM3 causal text | `lfm3` ([publisher GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF)) |
| LiquidAI LFM3-VL-2B still images and text | `lfm3` and the `lfm3vl` projector. The Q4_K_M text model and F16 vision tower ran with the native SSD reader. [Publisher GGUF pair](https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF/tree/1add221a5ea6c047fcf1eaaf2d247939d7cf8849) · [Upstream graph](https://github.com/ggml-org/llama.cpp/blob/441d0459869d534e94919e61c2193b4b7e8ef4a4/tools/mtmd/models/lfm3vl.cpp) |
| StarCoder, CodeShell, MainCoder, Refact, StableLM, SmolLM3, OpenELM | `starcoder`, `starcoder2`, `codeshell`, `maincoder`, `refact`, `stablelm`, `smollm3`, `openelm` |
| DBRX, Grok, Arctic, AFMoE, GroveMoE, dots, SmallThinker | `dbrx`, `grok`, `arctic`, `afmoe`, `grovemoe`, `dots1`, `smallthinker` |
| Apertus, Arcee, BitNet, Deci, Jais, Orion, Pangu Embedded, PLM, Seed-OSS, Xverse | `apertus`, `arcee`, `bitnet`, `deci`, `jais`, `jais2`, `orion`, `pangu-embedded`, `plm`, `seed_oss`, `xverse` |
| BERT and related encoders, Llama Embed, Gemma Embedding | `bert`, `modern-bert`, `neo-bert`, `nomic-bert`, `nomic-bert-moe`, `jina-bert-v2`, `jina-bert-v3`, `eurobert`, `llama-embed`, `gemma-embedding` |
| Dots3 Note Preview target text | `dots3note` with sparse and sliding-window MLA |
| Tencent Hy4 target text | `hy_v4` with gated MLA and optional sparse attention with shared indexers |
| Tencent Hy4 Flash text and images | `hy_v4_flash` with pooled sparse attention, sliding-window MLA, latent experts and the matching `hy_v4_flash` GGUF projector |
| Nanbeige 4.2 | `nanbeige` with reused weight blocks and independent KV history per pass |
| Ricursive Ripple target text | `ricursive` with gated sliding-window and full attention |
| MiniMax M3 text and images | `minimax-m3` text with the matching `minimax_m3` image projector |
| Kimi K3.1 Pro target text | `kimi-k31` with native KDA, sparse latent attention and routed/shared experts |
| Xing4.0 29B A4B target text | `xing4_0` with multi-head latent attention, four-stream hyper-connections and shared/routed experts |
| Poolside Laguna XS.2, S-2.1 and M.1 text | `laguna` with full and sliding-window attention and per-head or per-element output gating |
| inclusionAI Ling 3.0 text | `bailingmoe3` hybrid KDA and gated MLA with routed and shared experts |
| OpenBMB MiniCPM5 MoE text | `minicpm5_moe` gated attention with shared and routed experts |
| JetBrains Mellum2 and Mellum2.1 coding models | `mellum` target generation with full and sliding-window attention ([JetBrains GGUFs](https://huggingface.co/JetBrains/Mellum2.1-12B-A2.5B-Instruct-GGUF/tree/a7b59537ac5f9405d641b1dbef6ba3a6ba8c0ab1)) |
| Meta Muse Glimmer 30B text and image input | `muse-glimmer` with the matching vision projector ([Meta GGUFs](https://huggingface.co/meta-models/Muse-Glimmer-30B-GGUF/tree/b44f1072cf75e918a1b82a3a17b45c4389b076e7)) |
| EmbeddingGemma 2 text, image and audio embeddings | `gemma-embedding2` with optional Gemma 4 vision/audio projector |
| T5/Flan-T5 and T5 encoder | `t5`, `t5encoder` |
| Dream, LLaDA, RND1 (diffusion) | `dream`, `llada`, `llada-moe`, `rnd1` |
| CogVLM, PaddleOCR, Chameleon (text output), WavTokenizer (audio decoder) | `cogvlm`, `paddleocr`, `chameleon`, `wavtokenizer-dec` |
| Tiny-Voca English speech synthesis | `tiny-voca` with the matching `tiny_voca` audio generator GGUF |
| hexgrad Kokoro 82M speech synthesis | `kokoro` with the matching Kokoro audio generator GGUF ([GGUF checkpoint](https://huggingface.co/prithivMLmods/Kokoro-82M-GGUF/tree/0561aa042111af213bde635518b7589cc4955e76)) |
| Kyutai Pocket TTS speech synthesis | `pockettts` with its `pockettts_gen` audio generator GGUF. Supports plain text, built-in voices packaged with the generator, and conditioning from a local audio file. [Kyutai checkpoint](https://huggingface.co/kyutai/pocket-tts) |
| Kyutai Hibiki | `moshi` uses a `moshi` input encoder and `moshi_gen` audio generator in the same projector. It translates French audio to English text and 24 kHz speech. [Publisher GGUFs](https://huggingface.co/ggml-org/hibiki-1b-GGUF/tree/9273d3322823160c6641962b05d6818c5f6457b0) |
| Zonos3 Mini | `zonos3` generates 44.1 kHz speech. The published BF16 generator includes preset voices and its MECT reference encoder. [Publisher GGUFs](https://huggingface.co/prithivMLmods/ZONOS3-Mini-GGUF/tree/9524c6be6be9e03cbd5826c0b426ddb26aca7831) |
| Resemble AI Chatterbox Turbo and Multilingual | Run the GPT-2 Turbo or Llama Multilingual backbone with its matching `chatterbox` speech projector and `inferssd llama tts`. Select `--tts-voice default` or supply `--tts-speaker-file`. Both share the native SSD weight budget. [Turbo GGUFs](https://huggingface.co/ggml-org/chatterbox-turbo-GGUF/tree/66f0393558d0ac1e0337e23a4d15f26e8eca0e12) · [Multilingual GGUFs](https://huggingface.co/ggml-org/chatterbox-GGUF/tree/a5c19d4a1377a265a3488d13d9ef53314cc06e81) |
| Clef and Clef-Omni | `clef` and `clef-omni` return choices, scores and binary decisions through `POST /v1/systemone`. The Omni variant accepts image and audio inputs with its matching projector. Trained backbone slices exercised both families. [Clef-Omni weights](https://huggingface.co/gecBurton/clef-omni-gguf/tree/128ec9a955ab3aa3968740715235022165df1a7d) |
| Microsoft VibeVoice ASR | `vibevoice_asr` maps offline 24 kHz audio to Qwen2 input embeddings. The complete Q8 projector produced identical embeddings with resident weights and 64 MiB SSD staging on macOS. [Microsoft checkpoint](https://huggingface.co/microsoft/VibeVoice-ASR-HF) |
| Granite Speech 4.0 and Speech Plus 4.1 | `granite_speech` converts PCM to audio tokens and feeds them to the text decoder. The complete models matched upstream on nine- and ten-token transcriptions on macOS. [Speech Plus weights](https://huggingface.co/ibm-granite/granite-speech-4.1-2b-plus-GGUF/tree/a5df5dc8481728304dad77f60f151c0da09e15b1) |
| MiniCPM-V 4.6, MiniCPM OCR and MiniCPM-V 4.7 | `minicpmv4_6` and `minicpmv4_7` vision projectors share the SSD reader. The 4.7 text GGUF supplies the positional section order for a tiled canvas. |
| Qwen3-TTS 12Hz speech synthesis | `qwen3tts` with a matching `qwen3tts_gen` audio generator GGUF. The `qwen3tts_spkenc` sidecar tensors add reference voice conditioning. [Published 0.6B Base pair](https://huggingface.co/mradermacher/Qwen3-TTS-12Hz-0.6B-Base-GGUF/tree/0762b31e9cd99274d49dca4e895bd81863134f08) |

Run Tiny-Voca with `inferssd llama tts -m MODEL.gguf -mm MMPROJ.gguf -p "Hello!" --output speech.wav`.
Use `--tts-voice F2` for the other built-in voice. `--ssd-weight-budget-mib 2` explicitly runs the encoder,
the projector and the two frame stacks with a shared SSD weight budget. [Publisher GGUFs](https://huggingface.co/ggml-org/tiny-voca-GGUF/tree/cd50a37f77b8b75923624e1d70f9ea202fe4e969)

Kokoro uses the same tool with its paired `--mmproj` and a built-in voice such as `--tts-voice af_heart`.
Pass `--tts-phonemes -p "həlˈO wˈɜɹld."` for GGUFs that ship without the English pronunciation dictionaries.
When a GGUF embeds the English text-to-phoneme template and dictionaries, `-p "Hello world."` accepts plain text.
The encoder and audio generator share the SSD weight budget.

Run Pocket TTS with `inferssd llama tts -m MODEL.gguf -mm GENERATOR.gguf -p "Hello world." --output speech.wav`.
Add `--tts-voice NAME` for a built-in voice or `--tts-speaker-file reference.wav` for a reference recording.
The causal text model, audio generator and reference encoder use the same native SSD weight placement.

Run Qwen3-TTS with `inferssd llama tts -m TALKER.gguf -mm GENERATOR.gguf -p "Hello world." --tts-lang en --output speech.wav`.
Add `--tts-speaker-file reference.wav` to condition on a recording. If the generator includes the reference tokenizer, `--tts-speaker-text "Transcript of the recording"` also conditions the speech on its codec frames. This mode uses reference clips up to 30 seconds. The talker, code predictor, waveform decoder and optional reference encoders share the native SSD path. On Windows and macOS, the native audio tool selects SSD placement when the combined weights exceed the available host weight budget. An explicit `--ssd-weight-budget-mib` overrides that selection.

The native path follows [Qwen3-TTS support](https://github.com/ggml-org/llama.cpp/commit/07132750825a4f2d27a547cd9cdde1c6f6001885) and [reference transcript conditioning](https://github.com/ggml-org/llama.cpp/commit/8c16babba5d4c66e28a19d86e572e4b04f522d52).

## Hibiki speech translation

Run the bundled speech command with the text GGUF, the matching combined audio projector and a French input recording. It prints the translation and writes a mono 24 kHz WAV. The loader uses the same host budget for both files.

```sh
inferssd llama tts -m hibiki-1b-Q8_0.gguf --mmproj mmproj-hibiki-1b-BF16.gguf \
  --audio french.wav --output english.wav
```

On macOS, the complete 1B model translated a 39-frame recording. The native command and the b12900 realtime server produced the same text and 71,040 samples. The native resident and 64 MiB SSD runs produced identical WAVs. The upstream waveform differed. [Upstream audio graph](https://github.com/ggml-org/llama.cpp/blob/441d0459869d534e94919e61c2193b4b7e8ef4a4/tools/mtmd/models/moshi.cpp)

## IBM Granite Switch

Granite Switch GGUFs use the native text graph. The graph keeps adapter selections in the sequence KV cache and reads the selected LoRA weight slots through the CPU SSD path when weight streaming is enabled. Checkpoints with the embedded Decision adapter support both text generation and `/v1/systemone`. Decision requests use the checkpoint's System One template and keep their KV state separate from text generation.

The port uses llama.cpp [Granite Switch support](https://github.com/ggml-org/llama.cpp/commit/157b81fe6dbfec7d7ce91ef7cd9c6bc0c218d6fe), the [MultiSwitch converter fix](https://github.com/ggml-org/llama.cpp/commit/59d5fad7c111d30a547d690b69235ed9e05c035d), and the [b12900 graph and converter](https://github.com/ggml-org/llama.cpp/tree/441d0459869d534e94919e61c2193b4b7e8ef4a4). IBM publishes the [Granite Switch 4.1 8B GGUF](https://huggingface.co/ibm-granite/granite-switch-4.1-8b-GGUF).

## IBM Granite Swash

The native `granite_swa` graph runs GraniteSWA and GraniteMoeSWA GGUFs. It uses the shared cache for full and sliding-window attention, reads attention sinks from the checkpoint, and streams dense and routed expert weights with the native SSD budget. The converter accepts both `GraniteSWAForCausalLM` and `GraniteMoeSWAForCausalLM`.

The implementation follows [Granite SWA support](https://github.com/ggml-org/llama.cpp/commit/7221e24f579efbb5fd2a2ced1fffaef1aff2fe0d) and the [b12900 graph and converter](https://github.com/ggml-org/llama.cpp/tree/441d0459869d534e94919e61c2193b4b7e8ef4a4). IBM publishes [Granite Swash 2B](https://huggingface.co/ibm-granite/granite-swash-2b) and [Granite Swash 3B A600M](https://huggingface.co/ibm-granite/granite-swash-3b-a600m) source checkpoints.

## Dots3 Note Preview

The native `dots3note` graph keeps sparse and sliding-window attention in separate caches. The SSD loader streams dense and expert weights for target generation. The converter accepts the published BF16 and block-scaled FP8 text weights and keeps bundled NextN metadata. Media input and NextN execution have separate support paths.

The port follows [llama.cpp Dots3 Note support](https://github.com/ggml-org/llama.cpp/commit/5a32f7b66ef6cfb3e60deea26e3454cc6ad3438c), the [partial-state correction](https://github.com/ggml-org/llama.cpp/commit/e467e5b5e5ba43071d6151b3d881deb9300d000e), and the [b12900 text graph](https://github.com/ggml-org/llama.cpp/blob/441d0459869d534e94919e61c2193b4b7e8ef4a4/src/models/dots3note.cpp). The quantized releases are available as [ggml-org GGUFs](https://huggingface.co/ggml-org/dots3-note-prev-GGUF/tree/e5e7f6692337c0782c2bb4e2395174fd99879448).

## Kimi K3.1 Pro

The native `kimi-k31` graph uses Kimi Delta Attention in recurrent layers and gated sparse latent attention in full-attention layers. The sparse indexer follows the same native cache slots as attention. KDA, cross-layer attention residuals, SiTU and experts share the Kimi K3 implementation. Compatible separate expert tensors can use the native grouped SSD executor.

Use the [KarLexAI Kimi K3.1 Pro GGUFs](https://huggingface.co/KarLexAI/Kimi-K3.1-Pro-GGUF/tree/0f362b9a0f7072f21571972189142a9ad219811b) or the small [public architecture fixture](https://huggingface.co/akopytko/tiny-kimi-k3.1-pro-GGUF/tree/9eec6eb221aed543ee1efdc5e918c0fee036dadc). The sparse attention graph follows [llama.cpp b12900](https://github.com/ggml-org/llama.cpp/blob/441d0459869d534e94919e61c2193b4b7e8ef4a4/src/models/kimi-k31.cpp).

## MiniMax M3

The native `minimax-m3` graph uses MiniMax Sparse Attention with flash attention enabled. It uses the shared native KV and indexer placement and reads dense and expert weights through the native SSD path. Keep flash attention enabled for the published sparse-attention behavior.

Use the [Unsloth GGUFs](https://huggingface.co/unsloth/MiniMax-M3-GGUF/tree/abdce34b5ab2e7dd9260130415c01a1f25561210) or convert the text weights of the [original MiniMax release](https://huggingface.co/MiniMaxAI/MiniMax-M3/tree/8f11016727d9e05be3ca12d45ce8ad88ccb2bafe) with `engine/convert_hf_to_gguf.py`. The text graph follows [llama.cpp b12900](https://github.com/ggml-org/llama.cpp/blob/441d0459869d534e94919e61c2193b4b7e8ef4a4/src/models/minimax-m3.cpp).

For image input, pass the matching projector GGUF with `--mmproj`. The projector shares the native SSD budget with the text model and uses the published spatial RoPE and two-stage patch merger. The raw converter can export the projector separately with `engine/convert_hf_to_gguf.py --mmproj`. Compatible BF16 and F16 projectors are available from [Bartowski](https://huggingface.co/bartowski/MiniMax-M3-GGUF/tree/2ee48e5fcf21a2522ee2fb9ffaa15592ec5498e6). The vision graph follows [llama.cpp #25113](https://github.com/ggml-org/llama.cpp/pull/25113).

## Ricursive Ripple

Ripple GGUFs use the native `ricursive` text graph. Sliding-window layers use RoPE and full-attention layers use no positional encoding. Both share the model's scaled embeddings for the learned value residual. The native SSD reader supplies the dense attention and feed-forward weights as needed.

Use the [published Ripple GGUF](https://huggingface.co/AtomicChat/Ripple-65B-Preview-GGUF/tree/df550a7178a87bbfb6ee2bdbd37603c553d536ee) or convert the [original Safetensors](https://huggingface.co/ricursiveAI/Ripple-65B-Preview/tree/d58dbcf43344e27494a40cec6727e180450f4a6b) with `engine/convert_hf_to_gguf.py`. The loader supports the current `attn_vres_lambda` GGUF key and the earlier `attn_valres` spelling. The graph follows [llama.cpp b12900](https://github.com/ggml-org/llama.cpp/blob/441d0459869d534e94919e61c2193b4b7e8ef4a4/src/models/ricursive.cpp).

## Tencent Hy4

The native `hy_v4` graph runs target text generation with gated multi-head latent attention and independent hyper-connections. Sparse-attention GGUFs can share an indexer across layers. Dense, shared and routed expert weights use the native SSD path. The converter accepts the upstream Hy4 Preview text architecture.

The port follows [llama.cpp Hy4 support](https://github.com/ggml-org/llama.cpp/commit/49c0dc82b849344f945b14ab997386bd793369ae) and the [b12900 text graph](https://github.com/ggml-org/llama.cpp/blob/441d0459869d534e94919e61c2193b4b7e8ef4a4/src/models/hy-v4.cpp). Tencent links the [AngelSlim Hy4 GGUFs](https://huggingface.co/AngelSlim/Hy4-GGUF/tree/3ab6319e385d482075b5e9eb6e4bc1c3ffede8ec).


## Tencent Hy4 Flash

The native `hy_v4_flash` graph shares InferSSD's sparse and sliding-window KV caches. It uses pooled attention, independently routed latent experts, and n-gram Engram row lookups. The native SSD reader can fetch raw E4M3 lookup rows from a separate GGUF shard. The text converter accepts the publisher's BF16 and block-scaled FP8 checkpoints and preserves bundled NextN metadata where present. For image input, use a text GGUF with M-RoPE sections and pass the matching `hy_v4_flash` projector with `--mmproj`. The projector uses the native SSD weight reader. The raw converter exports text and projector GGUFs separately.

The port follows [llama.cpp HY V4 Flash support](https://github.com/ggml-org/llama.cpp/pull/32960) and the [b12900 model graph](https://github.com/ggml-org/llama.cpp/blob/441d0459869d534e94919e61c2193b4b7e8ef4a4/src/models/hy-v4-flash.cpp). The original conversion inputs are [Tencent BF16](https://huggingface.co/tencent/Hy4-flash/tree/1e3e4005da28b6ef7f53c1298b09c8e00bfc659e) and [Tencent FP8](https://huggingface.co/tencent/Hy4-flash-FP8/tree/8ae0de2741c06143d5f6132f980c52cc46abf287). Quantized GGUFs are available from [AngelSlim](https://huggingface.co/AngelSlim/Hy4-flash-GGUF/tree/c50d4dd30be42f2b91138e5731de0e2f32ad56b2).

## Xing4.0

The native `xing4_0` graph uses the shared compressed KV cache and streams dense, shared and routed expert weights through the native SSD loader. The converter accepts the published BF16 and block-scaled FP8 checkpoints and preserves any bundled NextN tensors. Target generation opens the trunk of those GGUFs. Speculative execution of the NextN blocks is separate from this compatibility entry.

The port follows [llama.cpp Xing4.0 support](https://github.com/ggml-org/llama.cpp/commit/45b6604b20f17b7d7638042306c0cd1b6af5999c) and the [b12900 text graph](https://github.com/ggml-org/llama.cpp/blob/441d0459869d534e94919e61c2193b4b7e8ef4a4/src/models/xing4-0.cpp). The publisher supplies [Xing4.0 29B A4B GGUFs](https://huggingface.co/XingChen-AGI/Xing4.0-29B-A4B-GGUF/tree/b09c435cab35ea6c70cb68d85133bb900b2dceeb).

## Poolside Laguna

The native `laguna` text graph streams dense, routed and shared expert weights through the shared SSD loader. It supports checkpoints with full attention alone or mixed full and sliding-window attention, including per-head and per-element output gates. Poolside supplies a separate DFlash draft GGUF for speculative decoding. This compatibility entry covers target generation.

The port follows [llama.cpp Laguna support](https://github.com/ggml-org/llama.cpp/commit/1f66c3ce1c26c95db3fadb734086c7d9fba23bb9) and the [b12900 text graph and converter](https://github.com/ggml-org/llama.cpp/tree/441d0459869d534e94919e61c2193b4b7e8ef4a4). Poolside publishes the [Laguna S-2.1 GGUFs](https://huggingface.co/poolside/Laguna-S-2.1-GGUF/tree/19036076775e9ba6758595f78af99cb976ef8ff0).

## BailingMoE3

The native text graph runs Ling 3.0 target models with Kimi Delta Attention and gated multi-head latent attention. Routed and shared expert weights use the native SSD loader, with per-layer SwiGLU limits where supplied. The converter preserves embedded NextN tensors and their metadata. Separate speculative draft execution and Ling 3.0 VL image input are outside this compatibility entry.

The port follows [llama.cpp BailingMoE3 support](https://github.com/ggml-org/llama.cpp/commit/373336672029b12e09f272bc027cc801345a3fd6) and the [b12900 text graph](https://github.com/ggml-org/llama.cpp/blob/441d0459869d534e94919e61c2193b4b7e8ef4a4/src/models/bailingmoe3.cpp). The publisher provides the [Ling 3.0 Tiny raw checkpoint](https://huggingface.co/inclusionAI/Ling-3.0-tiny/tree/9a98e35fe1c9ee255f78dd64771c7ae15a799481).

## MiniCPM5 MoE

The native `minicpm5_moe` text graph uses gated attention, a dense prefix, and shared and routed experts. Its GGUF converter keeps the MiniCPM5 tokenizer and separates the combined query and gate tensor. The compatibility entry covers target generation. DSpark uses a separate speculative-decoding path.

The port follows [llama.cpp MiniCPM5 MoE support](https://github.com/ggml-org/llama.cpp/commit/e18d1b21505423004e48b85403e3c699407e97c1) and the [MiniCPM5 tokenizer](https://github.com/ggml-org/llama.cpp/commit/9777256c3130fa3201327bfab44bae187f7caea2).

## JetBrains Mellum

The native `mellum` graph runs text generation and streams expert weights through the shared SSD path. Use the standalone target GGUF or the target layers of a bundled MTP checkpoint. Full-attention layers use YaRN and sliding-window layers use plain RoPE. The converter preserves the bundled draft tensors and their metadata. Speculative decoding requires a separate sliding-window draft cache.

The port follows [llama.cpp Mellum support](https://github.com/ggml-org/llama.cpp/commit/4fb16eccce5e451b40014355f97374d692480a4d) and the [router and RoPE metadata updates](https://github.com/ggml-org/llama.cpp/commit/a6b91d8c5e0bd3849a4862c7561ea18d9483b986).

## Meta Muse Glimmer

The native text graph uses full and sliding-window attention. RoPE applies to the sliding-window layers. Pass the matching `--mmproj` to process images. The target model and projector use the native weight budget. This compatibility entry covers target-model generation and image input. DFlash draft checkpoints use a separate architecture.

The converter supports the raw [Muse Glimmer checkpoint](https://huggingface.co/meta-models/Muse-Glimmer-30B/tree/1297fd7dfeac4598948a5d15886968435c81c2b7) with separate text and `--mmproj` outputs. The port follows [llama.cpp Muse Glimmer support](https://github.com/ggml-org/llama.cpp/commit/62bf73d25c53b8161f8a22894d4f90c4aebbd7d0).

## DeepSeek V3.2

The native `deepseek32` target graph selects attention candidates with a sparse
indexer. The indexer and compressed attention use matching KV histories. The
native SSD loader places and streams the weights, including routed experts.
The Safetensors converter preserves the F32 indexer projection and bundled
NextN tensors. This entry covers target generation. The bundled NextN graph
requires a separate speculative-decoding implementation.

The port follows the [llama.cpp b12900 DeepSeek V3.2 target graph](https://github.com/ggml-org/llama.cpp/blob/441d0459869d534e94919e61c2193b4b7e8ef4a4/src/models/deepseek32.cpp).

## Mistral Large 4

The native `mistral-large4` target graph loads the published text GGUFs and streams routed experts through the shared SSD path. Sparse indexer layers share the appropriate MLA history, including layers with different RoPE placement. This entry covers text generation. Vision input and the DSpark draft need their matching native graphs.

The port follows [llama.cpp Mistral Large 4 support](https://github.com/ggml-org/llama.cpp/pull/31376). The [pinned ggml-org GGUFs](https://huggingface.co/ggml-org/Mistral-Large-4-1T-A52B-GGUF/tree/7d4f13b81e55e1223b3c125a58af4c19bb1ddf6a) include split checkpoints.

## Multimodal models

The native server accepts a matching projector GGUF with `--mmproj`. Supported image-input families include LLaVA 1.5/1.6, MiniCPM-V, Pixtral, InternVL 2.5/3, Qwen2-VL, Qwen2.5-VL, Qwen3-VL, LFM2-VL and the vision-capable Gemma 3/4 variants. Supported audio-input families include Ultravox 0.5, Voxtral Mini, Qwen2-Audio, Qwen3-ASR and Gemma 4 E2B/E4B. Qwen2.5-Omni supports image and audio input. [InferSSD projector dispatch](../engine/tools/mtmd/clip.cpp) · [llama.cpp multimodal model list](https://github.com/ggml-org/llama.cpp/blob/08dc1cea9e96f2f6fab5ba0dcb29d5f2b802090d/docs/multimodal.md#pre-quantized-models)

### EXAONE 4.5

Use the publisher's `exaone4` text GGUF with its `exaone4_5` vision projector. The
native projector uses the shared GGUF weight budget and supports grouped-query
vision attention, mixed full and windowed attention, and the publisher's image
resizing and marker tokens. The bundled NextN weights are reserved for a
speculative decoder. [Publisher GGUFs](https://huggingface.co/LGAI-EXAONE/EXAONE-4.5-33B-GGUF/tree/0e969634ef24db05151b435970297a6dee634b7e) · [upstream vision port](https://github.com/ggml-org/llama.cpp/pull/21733)
