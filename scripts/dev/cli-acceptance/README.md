# Installed CLI acceptance checks

Run from the repository root with Python 3.9 or later. The scripts use only the standard
library. The offline checks need a working CLI and its matching native resources. The live
checks start real engines on loopback, so use an idle machine and a dedicated test account.
The scripts never start a coding client or grant tool permissions.

## Apple silicon and Linux GPU

Follow the [source build prerequisites](../../../docs/getting-started/quickstart.md).
Use a full checkout of a branch published in the upstream repository. The installer
clones that branch and needs network access. For a detached checkout, set
`INFERSSD_REF` to the published source branch before running this block.

```sh
set -eu
INFERSSD_REF="${INFERSSD_REF:-$(git branch --show-current)}"
: "${INFERSSD_REF:?Set the published source branch}"
TEST_ROOT=$(mktemp -d /tmp/inferssd-cli.XXXXXXXX)
export INFERSSD_HOME="$TEST_ROOT/data" INFERSSD_BIN_DIR="$TEST_ROOT/bin"
unset INFERSSD_RESOURCES INFERSSD_PACKAGES PYTHONPATH
INFERSSD_REF="$INFERSSD_REF" sh scripts/install.sh
CLI="$INFERSSD_BIN_DIR/inferssd"
RESOURCES="$INFERSSD_HOME/current/engine-resources.json"
QA=scripts/dev/cli-acceptance
"$CLI" --version --json
python3 -I -B "$QA/contract.py" --stage v1 --cli "$CLI" --resources "$RESOURCES"
```

For an existing installation, set `CLI`, `RESOURCES` and `QA` directly and run the
last two commands. The expected summary is `v1: 23/23 passed`. The command
checks help, exit codes, model discovery, JSON diagnostics and attach errors using small
fixtures in a temporary home. It requires no model download or running server.

On Linux use a systemd session with cgroup v2. Pick the intended device before testing.
Set `BACKEND` to `Metal` on Apple silicon or `CUDA`, `ROCm` or `Vulkan` on Linux.
Use a local chat GGUF or the first shard of a complete set. The source build must
match the Git revision in the checkout.

```sh
MODEL=/absolute/path/to/chat.gguf
BACKEND=Metal
python3 -I -B "$QA/live.py" --cli "$CLI" --resources "$RESOURCES" \
  --revision "$(git rev-parse HEAD)" --require-backend "$BACKEND" --model "$MODEL"
```

A successful run exits zero and prints one JSON object with `passed: true`,
`same_process_and_run: true`, three entries in `gpu_runs` and `normal_cleanups: 3`.

- The script starts `serve`, checks `doctor`, attaches twice and verifies the original
  PID and run. After stopping the owner, the next attach must exit 1 without a new run.
  Standalone `chat` and legacy `cli` must each answer and clean up their own engine.
- For each launch, `--require-backend` checks build capabilities, positive layer
  offload and a nonzero model buffer on the requested backend. A host buffer alone
  fails. Omitting the flag skips GPU validation. Omitting `--revision` skips the
  checkout comparison for a separately built package.
- The CLI measures the machine in a temporary home. Pass `--machine /path/to/machine.json`
  to reuse a profile from this host. The default context is 8192 tokens. Increase
  `--timeout` (seconds per operation) on slow machines. The script checks for
  nonempty answers. Reserve `--expected` for a deterministic fixture.
- On failure, live diagnostics stay at the private location printed on stderr. Check
  the run's cleanup receipt and port before removing it. Share the JSON summary
  only. Keep prompts, raw logs, credentials and personal paths private.

## Optional macOS package upgrade and rollback

On an Apple silicon Mac meeting both packages' minimum OS version, use a non-root
test account. Prepare two trusted archives with the matching `<package-name>.json`
sidecars from [package-macos.sh](../../release/package-macos.sh). The baseline must
have the original five commands and the candidate must have the nine CLI commands.
Use a single-file chat GGUF and reserve space for copies of both packages and the model.
Choose a new output file.

```sh
python3 -I -B scripts/dev/cli-acceptance/macos_package.py \
  --baseline "$OLD_ARCHIVE" --candidate "$NEW_ARCHIVE" \
  --model "$MODEL" --out "$TEST_ROOT/macos-package.json"
```

The script verifies the archives, installs from local files, exercises the installed
and packaged commands, tests interactive selection and attachment, then reactivates
the old version. It checks the model digest and cleanup across 12 engine launches.
Only `"status": "passed"` means the real upgrade and rollback completed.

Use `--check-only` on any OS to inspect inputs without executing the packages.
This reports `inputs_only`. Use `--audit` on the Mac to include the release package
checker in a full run. The two flags are mutually exclusive.

## Script self-tests

Run `python3 -I -B scripts/tests/test-cli-acceptance.py` on any host. The tests use
synthetic archives and logs and never start a real model.
