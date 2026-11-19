#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != "--cpu-only" ) ]]; then
  printf 'Usage: bash tools/test_all.sh [--cpu-only]\n' >&2; exit 2
fi
mkdir -p .cache/tmp
export TMPDIR="$PWD/.cache/tmp/"
export XDG_CACHE_HOME="$PWD/.cache"
export PIP_CONFIG_FILE=/dev/null
export PIP_CACHE_DIR="$PWD/.cache/pip"
export HF_HOME="$PWD/.cache/huggingface"
export ASAN_OPTIONS="halt_on_error=1"
export UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1"
if [[ ! -x .venv/bin/python ]]; then bash tools/setup_reference.sh; fi
.venv/bin/python -c 'import ssl; assert ssl.OPENSSL_VERSION.startswith("OpenSSL ") and ssl.OPENSSL_VERSION_INFO >= (1,1,1), "Recreate .venv with bash tools/setup_reference.sh: pinned libraries require OpenSSL"'
.venv/bin/python -m pip check
bash tools/download_model.sh
bash tools/download_model.sh models/qwen2.5-0.5b-instruct tools/qwen2-manifest.json
if [[ "${1:-}" != "--cpu-only" ]]; then cmake --preset release -DENGINE_METAL=ON; fi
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
printf 'CPU acceptance complete: native, HF references, ASan/UBSan, real-checkpoint smoke tests.\n'
if [[ "${1:-}" != "--cpu-only" ]]; then
  # No unavailable-device skip: the full milestone-3 suite must fail if the GPU
  # is inaccessible. CPU-only is an explicitly narrower diagnostic, never full acceptance.
  build/release/metal_tests build/release/metal-kernels.json
  .venv/bin/python tools/metal_reference.py --engine build/release/llm \
    --model models/qwen2.5-0.5b-instruct --cpu-report build/reference/qwen-reference.json \
    --output build/release/metal-reference.json
fi
