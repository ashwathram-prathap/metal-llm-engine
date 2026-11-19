#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
output="${1:-bench/runs/milestone2-$(date -u +%Y%m%dT%H%M%SZ)}"
case "$output" in /*|..|../*|*/../*|*/..) printf 'Use a repo-relative output path.\n' >&2; exit 1;; esac
if [[ -e "$output" ]]; then printf 'Choose a new output directory: %s\n' "$output" >&2; exit 1; fi
mkdir -p "$output" .cache/swift
export PIP_CACHE_DIR="$PWD/.cache/pip" HF_HOME="$PWD/.cache/huggingface"
# Clean build: a cached incremental build is not evidence of zero compiler warnings.
cmake --preset release 2>&1 | ruby bench/portable_log.rb > "$output/release-configure.txt"
cmake --build --preset release --clean-first 2>&1 | ruby bench/portable_log.rb > "$output/release-build.txt"
if rg -i 'warning:' "$output/release-configure.txt" "$output/release-build.txt"; then
  printf 'Release build must have zero warnings.\n' >&2; exit 1
fi
bash tools/test_all.sh 2>&1 | ruby bench/portable_log.rb > "$output/verification.txt"
cp build/reference/reference.json "$output/gpt2-reference.json"
cp build/reference/qwen-reference.json "$output/qwen-reference.json"
# Correctness and performance run sequentially to avoid contention.
ruby bench/measure_milestone2.rb "$output" | tee "$output/measurement.txt"
ruby bench/inspect_next_model.rb "$output"
xcrun swiftc -module-cache-path .cache/swift bench/chart.swift -o .cache/bench-chart
.cache/bench-chart "$output"
ruby bench/summarize_milestone2.rb "$output"
printf 'Saved verified measurements and chart to %s\n' "$output"
