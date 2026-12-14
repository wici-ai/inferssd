# Fixed benchmark text

These two prompts are excerpts from an invented English design document about a
rail telemetry store named Tessaline. The organizations, locations, incidents and
performance figures inside the text are fictional benchmark content, not project
claims. Both excerpts end with the same summarization instruction.

The filenames describe approximate source-text lengths, not rendered model token
counts. Keep the exact UTF-8 bytes, including the final newline. Verify them with
`sha256sum -c SHA256SUMS` (or `shasum -a 256 -c SHA256SUMS` on macOS) from this
directory. Record the actual token IDs and count returned by the tested server's
chat template; they depend on model tokenizer, template and reasoning settings.

- `prompt-512.txt` is the short A/B comparison input (fast, low-noise decode and
  prefill baseline used by `scripts/dev/verify-local.py` Phase 1 and short ABBA
  runs).
- `prompt-4096.txt` is the 4K fixed benchmark input used for formal 4K device
  acceptance (`bench/final_chat.py`) and optional Phase 1 long-prefill A/B runs.

End-to-end tool-use, multi-turn prefix-cache, and long-context (`> 32,768` token)
PR verification uses real captured Claude Code and Codex client traces in
[bench/traces](../traces/README.md) rather than synthetic benchmark prose.

The short ABBA driver and client have a 1,024-input-token limit, so they
intentionally reject the 4K input. Keeping that file does not schedule a short
ABBA run or waive that limit.

Use one user message, reasoning disabled, greedy decoding, a fixed output length,
EOS ignored and prompt caching disabled. A fresh process clears its application
caches but does not make the operating system's file cache cold. Record any OS
cache treatment explicitly and apply it equally to both comparison arms. Preserve
all attempts, including timeout, OOM and incomplete runs; see the parent benchmark
README for the result and ownership contracts.
