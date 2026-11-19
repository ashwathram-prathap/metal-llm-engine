#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -lt 1 || $# -gt 2 || ( "$1" != before && "$1" != after ) || ( $# == 2 && "$2" != --battery ) ]]; then
  printf 'Usage: bash bench/perf_q4.sh before|after [--battery]\n' >&2; exit 2
fi
export PATH="/opt/homebrew/bin:$PATH"
mkdir -p .cache/tmp
export TMPDIR="$PWD/.cache/tmp/" XDG_CACHE_HOME="$PWD/.cache" HF_HOME="$PWD/.cache/huggingface"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PIP_CONFIG_FILE=/dev/null PIP_CACHE_DIR="$PWD/.cache/pip"
unset LLM_METAL_PROFILE LLM_METAL_CAPTURE
result_root="${PERF_Q4_RESULTS:-bench/results/perf-q4}"
case "$result_root" in /*|..|../*|*/../*|*/..) printf 'Use a repo-relative results directory.\n' >&2; exit 2;; esac
out="$result_root/$1"
if [[ -e "$out/metadata.json" ]]; then printf 'Existing evidence must not be overwritten.\n' >&2; exit 2; fi
mkdir -p "$out"
for name in short long; do
  cp "bench/results/milestone4/$name-ids.json" "$out/"
  cp "bench/results/milestone4/$name-prompt.txt" "$out/"
done
cmake --build --preset release > "$out/build.txt" 2>&1
if rg -i 'warning:' "$out/build.txt"; then exit 1; fi
options=(--decode-only)
if [[ $# == 2 ]]; then options+=(--battery); fi
ruby bench/measure_milestone4.rb "$out" "${options[@]}" | tee "$out/measurement.txt"
