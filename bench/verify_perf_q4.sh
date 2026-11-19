#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
result_root="${PERF_Q4_RESULTS:-bench/results/perf-q4}"
case "$result_root" in /*|..|../*|*/../*|*/..) printf 'Use a repo-relative results directory.\n' >&2; exit 2;; esac
mkdir -p .cache/tmp "$result_root/verification"
export TMPDIR="$PWD/.cache/tmp/" XDG_CACHE_HOME="$PWD/.cache" HF_HOME="$PWD/.cache/huggingface"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PIP_CONFIG_FILE=/dev/null PIP_CACHE_DIR="$PWD/.cache/pip"
unset LLM_METAL_PROFILE LLM_METAL_CAPTURE
out="$result_root/verification"
if [[ ! -x .venv/bin/python ]]; then printf 'Existing pinned reference environment required; no installs.\n' >&2; exit 2; fi
cmake --build --preset release --clean-first 2>&1 | ruby bench/portable_log.rb > "$out/clean-build.txt"
if rg -i 'warning:' "$out/clean-build.txt"; then exit 1; fi
set +e
bash tools/test_all.sh 2>&1 | ruby bench/portable_log.rb > "$out/test-all.txt"
verification_status=$?
set -e
printf '%s\n' "$verification_status" > "$out/test-all-exit-code.txt"
if [[ "$verification_status" != 0 ]]; then exit "$verification_status"; fi
for preset in release reference sanitize; do
  ruby bench/portable_log.rb "build/$preset/Testing/Temporary/LastTest.log" > "$out/$preset-tests.txt"
done
for name in reference qwen-reference; do cp "build/reference/$name.json" "$out/$name.json"; done
for name in metal-kernels packed-kernels metal-reference packed-f16-reference packed-q4_0-reference; do
  cp "build/release/$name.json" "$out/$name.json"
done
for format in f16 q4_0; do
  .venv/bin/python tools/packed_reference.py --engine build/release/llm --evaluate build/release/llm_eval \
    --model "models/qwen2.5-7b-instruct-$format" --manifest tools/qwen7b-manifest.json \
    --output "$out/big-$format-reference.json" 2>&1 | ruby bench/portable_log.rb > "$out/big-$format-reference.txt"
done
for size in 0.5b 7b; do
  .venv/bin/python tools/verify_gguf.py --model "models/qwen2.5-$size-instruct-q4_0" \
    --gguf "models/gguf/qwen2.5-$size-q4_0.gguf" --output "$out/$size-byte-match.json"
done
if rg -i 'warning:' "$out/"*.txt; then exit 1; fi
printf '0\n' > "$out/exit-code.txt"
printf 'Full acceptance, both large-model references and Q4 byte audits passed.\n'
