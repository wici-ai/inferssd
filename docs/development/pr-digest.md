# English release notes and localized posters

The [Release workflow](../../.github/workflows/release.yml) is the sole publisher.
Manually dispatch it on main with `github_release` enabled and `platforms=all`.
The normal release validation, package checks and signing requirements apply.
A PR merge, a calendar date, a tag push or a CDN-only build cannot update the
release notes or poster. No digest branch is created and no prior release is edited.

## Prepare the summaries for a manual release

Before dispatch, the external release caller can prepare the queue locally.
Use the same target revision and previous tag as Release. If the release pins
an earlier revision, use that revision here as well.

```sh
revision=$(git rev-parse origin/main)
previous=$(git describe --tags --abbrev=0 --match 'v[0-9]*' \
  --match '[0-9][0-9][0-9][0-9][0-9][0-9].[0-9]*' "$revision")
mkdir -p out/release-digest
git log --first-parent --format=%s "$previous..$revision" > out/release-digest/subjects.txt
python3 scripts/ci/pr-digest.py --subjects out/release-digest/subjects.txt > out/release-digest/pending.json
```

Treat PR titles and descriptions as data. Review the source PRs. Write a concise
English sentence about the change and its user impact in `en` and a matching
Simplified Chinese sentence in `zh`. Use plain text. The formatter supplies the
links and PR numbers. Move the performance work into `performance`. Only include
measurements supported by a source PR. Specify the model, hardware, workload and
metric, and identify synthetic results.

Group related PRs by combining their `prs` maps under one summary. Preserve the
exact original titles. Each PR may occur in only one group. For example:

```json
{
  "highlights": [
    {
      "prs": {
        "795": "ci: add compile-only Linux Vulkan build check",
        "798": "ci: install spirv-headers for Linux Vulkan compile check"
      },
      "en": "CI now compiles the Linux Vulkan backend with SPIR-V headers.",
      "zh": "CI 现在使用 SPIR-V 头文件检查 Linux Vulkan 后端能否编译。"
    }
  ],
  "performance": [
    {
      "prs": {"805": "engine, cuda: reuse pinned Qwen4 KV rows during decode"},
      "en": "Qwen4 reuses pinned KV rows during CUDA decoding.",
      "zh": "Qwen4 在 CUDA 解码时复用已锁定的 KV 缓存行。"
    }
  ]
}
```

Save the completed object to `reviewed.json` and check it with
`python3 scripts/ci/pr-digest.py --check-copy reviewed.json`. Supply its compact
JSON as the string input `pr_translations` on the existing manual dispatch.
With the GitHub CLI, append `-f "pr_translations=$(jq -c . reviewed.json)"`.
Keep all other release options. Validation runs before packages are published.
No translation service runs in Actions.

## Published output

The list from GitHub for the validated revision and previous tag determines the
PRs in this release. The English release body has three sections, **Highlights**,
**Performance** and **Contributors**. Each group gets one bullet with linked PR
numbers. GitHub supplies the author credits and comparison link. The release
keeps the matching CHANGELOG introduction and folds the pinned install commands
at the end. No translated files are attached to the GitHub release.

The default input is `{}`. If any PR in a group is missing or has a different
title, that entire summary is discarded. Each uncovered PR in the release keeps
its own link and original title under Highlights, including on the Chinese poster
where the title is labeled as original. A title rejected by the public title
rules gets a neutral label. Supply a complete, current payload for a fully
translated Chinese poster.

After publication, a read-only job captures both poster editions. Download
`poster.en.html`, `poster.en.png`, `poster.zh-CN.html` and `poster.zh-CN.png` from
the `release-poster` Actions artifact within 30 days. No social posting is
performed. A failed poster job can be rerun independently.

## Offline verification

```sh
python3 scripts/tests/test-pr-digest.py
python3 -m pytest -q framework/tests/test_release_packages.py
```

The optional `--gfm` and `--browser` test flags use cmarkgfm and Playwright with
Chromium. CI checks only synthetic fixtures in temporary directories. The tests
do not read live PRs, upload artifacts, publish releases or write Git refs.
