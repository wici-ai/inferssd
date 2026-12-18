# Amazon Ergo

InferSSD's bundled engine reads `ergo` GGUF text weights and supports ungated `relu_sqr` routed experts (with per-expert post-MLP RMS normalization) in the grouped SSD expert executor. The architecture definitions are backported from [llama.cpp PR #33485](https://github.com/ggml-org/llama.cpp/pull/33485) (revision `c2f3eee984da93dd421d02f392d3fe8f987e48c7`).

The loader reads the GGUF tensor names of merged upstream commit `9b4a75c47316f83f3d14ab8ac1189d9f459b7c26` and also accepts the earlier `blk.%d.ffn_post_norm_shexp` shared-expert normalization tensor name used by pre-merge conversions.

> Note: Managed launcher support for automatic file-backed streaming of arbitrary oversized non-expert weights is tracked separately in follow-up work. With this change, run `ergo` GGUFs directly when non-expert weights fit in memory (with ungated routed experts handled either in memory or via the grouped SSD expert executor).

## Get a GGUF

Use a published `ergo` GGUF, such as the MXFP4 build in [ggml-org/Ergo-GGUF](https://huggingface.co/ggml-org/Ergo-GGUF), which comes in seven shards. Pass the first shard to `inferssd cli -m` or `inferssd serve -m`.
