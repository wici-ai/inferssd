# Bilingual GitHub release notes and poster

The [Release workflow](../../.github/workflows/release.yml) is the sole publisher.
Manually dispatch it on main with `github_release` enabled and `platforms=all`.
The normal release validation, package checks and signing requirements apply.
A PR merge, a calendar date, a tag push or a CDN-only build cannot update the
release notes or poster. No digest branch is created and no prior release is edited.

## Supply translations with the existing release dispatch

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

Treat titles as data. Keep the PR number and exact source `title`. Supply a concise
Simplified Chinese summary in `zh`, preserving identifiers, scope, units and negation.
The optional `en` field supplies an English summary. Keep or correct the `topic`
using one of `model`, `ssd`, `engine`, `hardware`, `launch`, `server`, `tests` or `project`.
Omit unfinished entries. A sample value for `pr_translations` follows.

```json
{"805":{"title":"engine, cuda: reuse pinned Qwen4 KV rows during decode","zh":"Qwen4 在 CUDA 解码时复用已固定的 KV 缓存行。","topic":"hardware"}}
```

Serialize the object once as compact JSON. Add it as the string input
`pr_translations` to the existing manual Release dispatch. With the GitHub CLI,
append `-f "pr_translations=$(jq -c . reviewed.json)"` to that command.
Preserve all other release options. The default is `{}`. Missing or stale translations
leave the original English title visible. There is no separate translation service.

## Published output

GitHub generates the change list from the previous tag to the validated revision.
The repository's release preparation step writes its normal installer instructions,
changelog introduction, normalized PR entries, contributor credits and comparison
URL. The formatter groups those PR entries by topic in the new release body.
Entries outside the selected release cannot be introduced by the translation file.
A title rejected by the public title rules retains its PR link with a neutral label.

All listed PRs appear in the bilingual body and three downloadable release assets
(`pr-digest.md`, `pr-digest.zh-CN.md` and `pr-digest.en.md`). Only the poster selects
one example per topic for the image. After successful publication the read-only
poster job renders the saved HTML to PNG. Download both from the `release-poster`
Actions artifact within 30 days. No social posting is performed. Re-run a failed
poster job independently of the release.

## Offline verification

```sh
python3 scripts/tests/test-pr-digest.py
python3 -m pytest -q framework/tests/test_release_packages.py
```

The optional `--gfm` and `--browser` test flags use cmarkgfm and Playwright with
Chromium. CI checks only synthetic fixtures in temporary directories. The tests
do not read live PRs, upload artifacts, publish releases or write Git refs.
