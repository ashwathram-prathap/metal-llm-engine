#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
output="${1:-bench/runs/$(date -u +%Y%m%dT%H%M%SZ)}"
if [[ -e "$output" ]]; then printf 'Choose a new output directory: %s\n' "$output" >&2; exit 1; fi
mkdir -p "$output" .cache/matplotlib
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
bash tools/download_model.sh > "$output/model-verification.txt"
cmake --workflow --preset build 2>&1 | ruby bench/portable_log.rb > "$output/build.txt"
HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false .venv/bin/python tools/reference.py \
  --engine build/release/llm --model models/gpt2 \
  --output "$output/reference.json" --plot "$output/reference.png" 2>&1 | ruby bench/portable_log.rb > "$output/reference.txt"
# Reference and engine benchmark run sequentially to avoid CPU contention.
ruby bench/measure.rb "$output"
printf 'Saved evidence and chart to %s\n' "$output"
