<!-- SPDX-License-Identifier: Apache-2.0 -->
# InferSSD contributor guidance

## Pull request scope

- State the single behavior or problem the PR addresses. Before opening or updating it,
  review the full diff against its actual target branch (`git diff <base>...HEAD`).
  For each hunk, identify what would break or go unverified if it were removed.
  Drop unrelated cleanup, formatting, optimizations and features.
- Reuse existing implementation and tests when they cover the change. Exercise the
  affected entry points and report what was verified at the submitted revision.
- On an open PR, read the outstanding review feedback, check whether it still applies
  to the current code and recheck the complete diff after fixes or a base change.
  Follow the repository's [contribution and review checklist](CONTRIBUTING.md).

## Native model support

- Use the bundled InferSSD engine for inference. Port support for upstream models
  such as Amazon Ergo into the native architecture, loader, graph and GGUF converter
  under `engine/`. Record the exact upstream revision when porting code.
- Use `inferssd-server --ssd-model-facts` as the source of architecture, shard
  and tensor facts. Use the shared launch strategy to select and budget SSD offload
  for any supported GGUF whose resident weights exceed available memory.
- Extend the existing GGUF source index, SSD readers, placement policy, host and
  GPU budgets, and backend transport where applicable. Preserve resident inference,
  tuned expert placement and normal CLI and server behavior.
- Validate changes through the packaged native entry points on Windows and macOS.
  Use a real checkpoint larger than RAM to verify automatic offload and record
  SSD reads, peak process memory, prefill and decode throughput. State which
  checkpoints, backends and devices were tested.
