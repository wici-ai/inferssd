#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

build_dir=$1
jobs=$2
shard=${3:-1}
shards=${4:-1}

if (( shards > 1 )); then
    manifest=$(mktemp -d)
    trap 'rm -rf "$manifest"' EXIT
    ctest --test-dir "$build_dir" --show-only=json-v1 -L '^ci$' \
        | "${PYTHON:-python3}" "$(dirname "$0")/ci-test-shard.py" "$shard" "$shards" "$manifest"
    # Tests in distinct shards run on separate runners. Resource-sensitive
    # device fixtures within each shard still use the runner serially.
    # Use anchored -R patterns instead of --tests-from-file, which CTest 3.28 ignores.
    status=0
    run_patterns() {
        local file=$1
        local parallel=$2
        local pattern
        while IFS= read -r pattern; do
            [[ -n "$pattern" ]] || continue
            ctest --test-dir "$build_dir" --output-on-failure --no-tests=error -L '^ci$' -R "$pattern" --parallel "$parallel" || status=$?
        done < "$file"
    }
    if [[ -s "$manifest/portable.regex" ]]; then
        run_patterns "$manifest/portable.regex" "$jobs"
    fi
    if [[ -s "$manifest/device.regex" ]]; then
        run_patterns "$manifest/device.regex" 1
    fi
    exit "$status"
fi

# SSD fixtures can reserve most of the test environment's memory or use all
# its CPUs. Keep those in their own serial pass and parallelize portable tests.
status=0
ctest --test-dir "$build_dir" --output-on-failure --no-tests=error -L '^ci$' -LE '^device$' --parallel "$jobs" || status=$?
ctest --test-dir "$build_dir" --output-on-failure --no-tests=error -L '^ci$' -L '^device$' --parallel 1 || status=$?
exit "$status"
