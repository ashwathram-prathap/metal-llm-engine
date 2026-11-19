#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="/opt/homebrew/bin:$PATH"
mkdir -p .cache/tmp .cache/swift
export TMPDIR="$PWD/.cache/tmp/" XDG_CACHE_HOME="$PWD/.cache" HF_HOME="$PWD/.cache/huggingface"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PIP_CONFIG_FILE=/dev/null PIP_CACHE_DIR="$PWD/.cache/pip"
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1
output="${1:-bench/runs/milestone4-$(date -u +%Y%m%dT%H%M%SZ)}"
case "$output" in /*|..|../*|*/../*|*/..) printf 'Use a repo-relative output path.\n' >&2; exit 2;; esac
if [[ -e "$output/metadata.json" || -e "$output/verification.txt" ]]; then
  printf 'Choose a fresh evidence directory.\n' >&2; exit 2
fi
mkdir -p "$output"
printf '%s\n' 'Milestone 4 preflight: pmset -g batt; pmset -g; llama-completion --version (cwd repo)' >> bench/results/session-log-2026-11-19.txt
pmset -g batt > "$output/power-battery.txt"
pmset -g | rg -i lowpowermode > "$output/power-lowpowermode.txt"
rg -q "'AC Power'" "$output/power-battery.txt"
rg -q 'lowpowermode\s+0\b' "$output/power-lowpowermode.txt"
llama-completion --version > "$output/llama-version.txt" 2>&1
rg -q b1b770d "$output/llama-version.txt"
bash tools/setup_llama_baseline.sh 2>&1 | ruby bench/portable_log.rb > "$output/baseline-setup.txt"
bash tools/download_model.sh models/qwen2.5-7b-instruct tools/qwen7b-manifest.json > "$output/big-download.txt"
bash tools/download_model.sh models/qwen2.5-0.5b-instruct tools/qwen2-manifest.json > "$output/small-download.txt"
cmake --preset release -DENGINE_METAL=ON 2>&1 | ruby bench/portable_log.rb > "$output/release-configure.txt"
cmake --build --preset release --clean-first 2>&1 | ruby bench/portable_log.rb > "$output/release-build.txt"
if rg -i 'warning:' "$output/release-configure.txt" "$output/release-build.txt"; then exit 1; fi
mkdir -p models/gguf
for size in 0.5b 7b; do
  label=small; manifest=tools/qwen2-manifest.json
  if [[ "$size" == 7b ]]; then label=big; manifest=tools/qwen7b-manifest.json; fi
  stem="qwen2.5-$size"
  source="models/$stem-instruct"
  for format in f16 q4_0; do
    packed="$source-$format"
    if [[ ! -f "$packed/model.safetensors" ]]; then
      conversion_source="$source"
      if [[ "$format" == q4_0 ]]; then conversion_source="$source-f16"; fi
      build/release/llm_quantize "$conversion_source" "$packed" "$format" > "$output/$label-$format-conversion.json" 2> "$output/$label-$format-conversion.txt"
    else cp "$packed/quantization.json" "$output/$label-$format-conversion.json"; fi
  done
  if [[ ! -f "models/gguf/$stem-f16.gguf" ]]; then
    .venv/bin/python tools/.bootstrap/llama.cpp/convert_hf_to_gguf.py "$source" --outtype f16 --use-temp-file \
      --outfile "models/gguf/$stem-f16.gguf" 2>&1 | ruby bench/portable_log.rb > "$output/$label-gguf-conversion.txt"
  fi
  if [[ ! -f "models/gguf/$stem-q4_0.gguf" ]]; then
    printf 'llama-quantize --pure --output-tensor-type q4_0 --token-embedding-type q4_0 models/gguf/%s-f16.gguf models/gguf/%s-q4_0.gguf Q4_0 1 (cwd repo)\n' "$stem" "$stem" >> bench/results/session-log-2026-11-19.txt
    llama-quantize --pure --output-tensor-type q4_0 --token-embedding-type q4_0 \
      "models/gguf/$stem-f16.gguf" "models/gguf/$stem-q4_0.gguf" Q4_0 1 > "$output/$label-llama-quantize.txt" 2>&1
  fi
  for format in f16 q4_0; do
    .venv/bin/python tools/prepare_gguf_metadata.py "models/gguf/$stem-$format.gguf" \
      --output "$output/$label-$format-token-metadata.json"
    .venv/bin/python tools/verify_gguf.py --model "$source-$format" --gguf "models/gguf/$stem-$format.gguf" \
      --output "$output/$label-$format-quantization-match.json"
  done
done
ruby bench/prepare_milestone4.rb "$output"
bash tools/test_all.sh 2>&1 | ruby bench/portable_log.rb > "$output/verification.txt"
printf '0\n' > "$output/verification-exit-code.txt"
for preset in release reference sanitize; do
  ruby bench/portable_log.rb "build/$preset/Testing/Temporary/LastTest.log" > "$output/$preset-tests.txt"
done
for name in reference qwen-reference; do cp "build/reference/$name.json" "$output/$name.json"; done
for name in metal-kernels packed-kernels metal-reference packed-f16-reference packed-q4_0-reference; do
  cp "build/release/$name.json" "$output/$name.json"
done
for format in f16 q4_0; do
  .venv/bin/python tools/packed_reference.py --engine build/release/llm --evaluate build/release/llm_eval \
    --model "models/qwen2.5-7b-instruct-$format" --manifest tools/qwen7b-manifest.json \
    --output "$output/big-$format-reference.json" 2>&1 | ruby bench/portable_log.rb > "$output/big-$format-reference.txt"
done
if rg -i 'warning:' "$output/verification.txt" "$output/"*-tests.txt "$output/"*-reference.txt; then
  printf 'Warning audit failed.\n' >&2; exit 1
fi
ruby bench/measure_milestone4.rb "$output" | tee "$output/measurement.txt"
ruby bench/summarize_milestone4.rb "$output"
printf '%s\n' 'xcrun swiftc -module-cache-path .cache/swift bench/chart_milestone4.swift -o .cache/chart-milestone4 (cwd repo)' >> bench/results/session-log-2026-11-19.txt
xcrun swiftc -warnings-as-errors -module-cache-path .cache/swift bench/chart_milestone4.swift -o .cache/chart-milestone4
.cache/chart-milestone4 "$output"
printf 'Verified milestone-4 evidence: %s\n' "$output"
