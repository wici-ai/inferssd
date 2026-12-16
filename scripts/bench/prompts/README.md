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

- `prompt-512.txt` is the short input: the first tier of [the benchmark](../README.md)
  and the default prompt of `scripts/dev/verify-local.py`'s same-device comparison.
- `prompt-4096.txt` is the 4K-tier input of the published performance figures and
  the benchmark's second tier.

End-to-end tool-use, multi-turn prefix-cache, and long-context (`> 32,768` token)
PR verification uses real captured Claude Code and Codex client traces in
[scripts/dev/traces](../../dev/traces/README.md) rather than synthetic benchmark prose.
