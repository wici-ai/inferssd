---
name: pr-checklist
description: Prepare an InferSSD change for a pull request or re-review. Use it to choose and run local checks, compare affected paths against main, and report reproducible results and outstanding device coverage.
license: Apache-2.0
---
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Prepare an InferSSD pull request

Follow the [developer checklist](../../../docs/pre-pr-checklist.md) on the proposed revision. Start with the observed behavior, the target commit and the existing function or contract the change extends.

1. Select each applicable row in the change table. Reproduce a fix on the baseline before testing the candidate. Check existing callers and configurations where the changed code is shared.
2. Run the applicable repository checks and exercise the actual CLI or API on available hardware. For inference changes, retain evidence that the requested model, backend and execution path handled the request.
3. For numerical or performance changes, compare both revisions on the same device. Check deterministic output under the reproducible configuration and work counters and timings under user defaults. Investigate unexpected differences before claiming a pass.
4. Fill in the [PR template](../../../.github/pull_request_template.md) with commands, revisions, results, and any remaining hardware checks. On re-review, rerun the checks affected by the new diff and update the evidence for each finding.

The local report describes what the author verified. After submission, hosted CI checks the proposed revision and device review selects platforms from the affected paths.
