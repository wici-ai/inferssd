#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

build_dir=$1
jobs=$2

# SSD fixtures can reserve most of the test environment's memory or use all
# its CPUs. Keep those in their own serial pass and parallelize portable tests.
status=0
ctest --test-dir "$build_dir" --output-on-failure --no-tests=error -L '^ci$' -LE '^device$' --parallel "$jobs" || status=$?
ctest --test-dir "$build_dir" --output-on-failure --no-tests=error -L '^ci$' -L '^device$' --parallel 1 || status=$?
exit "$status"
