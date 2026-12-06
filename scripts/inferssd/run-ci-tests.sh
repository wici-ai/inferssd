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
    status=0
    if [[ -s "$manifest/portable" ]]; then
        ctest --test-dir "$build_dir" --output-on-failure --no-tests=error --tests-from-file "$manifest/portable" --parallel "$jobs" || status=$?
    fi
    if [[ -s "$manifest/device" ]]; then
        ctest --test-dir "$build_dir" --output-on-failure --no-tests=error --tests-from-file "$manifest/device" --parallel 1 || status=$?
    fi
    exit "$status"
fi

# SSD fixtures can reserve most of the test environment's memory or use all
# its CPUs. Keep those in their own serial pass and parallelize portable tests.
status=0
ctest --test-dir "$build_dir" --output-on-failure --no-tests=error -L '^ci$' -LE '^device$' --parallel "$jobs" || status=$?
ctest --test-dir "$build_dir" --output-on-failure --no-tests=error -L '^ci$' -L '^device$' --parallel 1 || status=$?
exit "$status"
