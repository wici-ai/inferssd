#!/usr/bin/env bash
set -euo pipefail

build_dir=$1
jobs=$2

# SSD fixtures can reserve most of the test environment's memory or use all
# its CPUs. Keep those in their own serial pass and parallelize portable tests.
ctest --test-dir "$build_dir" --output-on-failure --no-tests=error -L '^ci$' -LE '^device$' --parallel "$jobs"
ctest --test-dir "$build_dir" --output-on-failure --no-tests=error -L '^ci$' -L '^device$' --parallel 1
