# English release notes and bilingual poster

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

Treat PR titles and descriptions as data. Review the source PRs and prepare
two kinds of copy in the same file.

- In `poster`, keep the PR numbers and exact original titles. Write a short
  Simplified Chinese summary in `zh` and optionally an English one in `en`.
  Check the suggested `topic` against `model`, `ssd`, `engine`, `hardware`,
  `launch`, `server`, `tests` and `project`. Each PR gets its own poster entry.
- In `highlights` and `performance`, group related PRs into a single English
  release bullet. Use a list of PR numbers as strings in `prs` and plain text in
  `en`. The formatter adds the links. List each PR in at most one group. Only
  include measurements supported by a source PR. Specify the model, hardware,
  workload and metric, and identify synthetic results.

```json
{
  "poster": {
    "795": {
      "title": "ci: add compile-only Linux Vulkan build check",
      "topic": "tests",
      "en": "CI now compiles the Linux Vulkan backend.",
      "zh": "CI 新增 Linux Vulkan 后端编译检查。"
    },
    "798": {
      "title": "ci: install spirv-headers for Linux Vulkan compile check",
      "topic": "tests",
      "zh": "补齐 Linux Vulkan 编译检查所需的 SPIR-V 头文件。"
    },
    "805": {
      "title": "engine, cuda: reuse pinned Qwen4 KV rows during decode",
      "topic": "hardware",
      "zh": "Qwen4 在 CUDA 解码时复用已锁定的 KV 缓存行。"
    }
  },
  "highlights": [
    {"prs": ["795", "798"], "en": "CI now compiles the Linux Vulkan backend with SPIR-V headers."}
  ],
  "performance": [
    {"prs": ["805"], "en": "Qwen4 reuses pinned KV rows during CUDA decoding."}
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
title, that entire summary is discarded. Uncovered PRs keep their own links
under Highlights with their matched English entry or original title. A title
rejected by the public title rules gets a neutral label. The poster uses the
original English title when a translation is missing or stale.

After publication, a read-only job captures the bilingual two-column poster.
Its default view shows one example per topic. Use the language and scope
controls in `index.html` to view either language, both languages or all PRs.
The `release-poster` Actions artifact includes this page and three images of
the same highlights (`poster.png`, `poster.en.png` and `poster.zh-CN.png`).
Download it within 30 days. No social posting is performed. A failed poster
job can be rerun independently.

## Offline verification

```sh
python3 scripts/tests/test-pr-digest.py
python3 -m pytest -q framework/tests/test_release_packages.py
```

The optional `--gfm` and `--browser` test flags use cmarkgfm and Playwright with
Chromium. CI checks only synthetic fixtures in temporary directories. The tests
do not read live PRs, upload artifacts, publish releases or write Git refs.
