# Fixed benchmark text

These three prompts are excerpts from an invented English design document about a
rail telemetry store named Tessaline. The organizations, locations, incidents and
performance figures inside the text are fictional benchmark content, not project
claims. All three excerpts end with the same summarization instruction.

The filenames describe approximate source-text lengths, not rendered model token
counts. Keep the exact UTF-8 bytes, including the final newline. Verify them with
`sha256sum -c SHA256SUMS` (or `shasum -a 256 -c SHA256SUMS` on macOS) from this
directory. Record the actual token IDs and count returned by the tested server's
chat template; they depend on model tokenizer, template and reasoning settings.

- `prompt-512.txt` is the short A/B comparison input (fast, low-noise decode and
  prefill baseline used by `scripts/dev/verify-local.py` Phase 1 and short ABBA
  runs).
- `prompt-4096.txt` is the mandatory general long-prompt E2E input (exercises
  multi-ubatch splitting, `prefill_refit`, and catches `ubatch=1` fallback) and
  is also used for formal 4K device acceptance.
- `prompt-36864.txt` is the mandatory engine/kernel long-prompt E2E input (renders
  strictly above 32,768 tokens across standard tokenizers, crossing the 8K KV
  growth/spill threshold, 16K Metal 2 GiB offset boundary, ~23K Vulkan 1 GiB
  storage-buffer boundary, and 32,768 KV/CUDA/Vulkan/Metal dispatch and index
  boundaries).

The short ABBA driver and client have a 1,024-input-token limit, so they
intentionally reject the 4K and 36K inputs. Keeping those files does not schedule
a short ABBA run or waive that limit.

Use one user message, reasoning disabled, greedy decoding, a fixed output length,
EOS ignored and prompt caching disabled. A fresh process clears its application
caches but does not make the operating system's file cache cold. Record any OS
cache treatment explicitly and apply it equally to both comparison arms. Preserve
all attempts, including timeout, OOM and incomplete runs; see the parent benchmark
README for the result and ownership contracts.
