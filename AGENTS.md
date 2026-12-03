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
