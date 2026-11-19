#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PIP_CACHE_DIR="$PWD/.cache/pip"
export HF_HOME="$PWD/.cache/huggingface"
export ASAN_OPTIONS="halt_on_error=1"
export UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1"
if [[ ! -x .venv/bin/python ]]; then bash tools/setup_reference.sh; fi
.venv/bin/python -m pip check
bash tools/download_model.sh
bash tools/download_model.sh models/qwen2.5-0.5b-instruct tools/qwen2-manifest.json
cmake --workflow --preset build
cmake --workflow --preset verify
cmake --workflow --preset build-sanitize
# Real checkpoint smoke tests complement the tiny sanitizer fixtures. The full
# HF suite runs above in Release; Debug sanitizer long-prefix tests are redundant.
build/sanitize/llm generate --model models/gpt2 --prompt 'The capital of France is' \
  --max-new-tokens 2 --cache true --json true
build/sanitize/llm generate --model models/qwen2.5-0.5b-instruct \
  --prompt 'Hi' --max-new-tokens 2 \
  --temperature 0.8 --top-k 20 --top-p 0.9 --seed 18 --json true
build/sanitize/llm chat --model models/qwen2.5-0.5b-instruct \
  --prompt '<|im_start|><|endoftext|>' --max-new-tokens 0 --json true
