#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .cache/tmp
export TMPDIR="$PWD/.cache/tmp/"
export XDG_CACHE_HOME="$PWD/.cache"
output="${1:-bench/runs/milestone3-$(date -u +%Y%m%dT%H%M%SZ)}"
case "$output" in /*|..|../*|*/../*|*/..) printf 'Use a repo-relative output path.\n' >&2; exit 2;; esac
if [[ -e "$output/metadata.json" || -e "$output/verification.txt" ]]; then
  printf 'Choose a fresh results directory: %s\n' "$output" >&2; exit 2
fi
mkdir -p "$output" .cache/swift
# This precondition is checked before building or benchmarking. No automatic
# tool installation: a missing compiler is an immediate stop.
if ! xcrun metal --version 2>&1 | ruby -ne 'puts $_ unless $_.start_with?("InstalledDir:")' > "$output/metal-compiler.txt"; then
  printf 'Metal compiler unavailable. Run: xcodebuild -downloadComponent MetalToolchain\n' >&2; exit 1
fi
# Preserve the session-start captures if this directory was prepared at preflight.
if [[ ! -f "$output/power-battery.txt" ]]; then pmset -g batt > "$output/power-battery.txt"; fi
if [[ ! -f "$output/power-lowpowermode.txt" ]]; then pmset -g | grep -i lowpowermode > "$output/power-lowpowermode.txt"; fi
cmake --preset release -DENGINE_METAL=ON 2>&1 | ruby bench/portable_log.rb > "$output/release-configure.txt"
cmake --build --preset release --clean-first 2>&1 | ruby bench/portable_log.rb > "$output/release-build.txt"
if rg -i 'warning:' "$output/release-configure.txt" "$output/release-build.txt"; then
  printf 'Release build has warnings.\n' >&2; exit 1
fi
verification_status=0
bash tools/test_all.sh 2>&1 | ruby bench/portable_log.rb > "$output/verification.txt" || verification_status=$?
printf '%s\n' "$verification_status" > "$output/verification-exit-code.txt"
# A GPU block must not prevent recording the available CPU evidence, but an
# incomplete CPU suite stops here. Full acceptance still exits nonzero below.
if ! rg -q '^CPU acceptance complete:' "$output/verification.txt"; then
  printf 'CPU verification did not complete. See %s/verification.txt\n' "$output" >&2; exit 1
fi
cp build/reference/reference.json "$output/gpt2-reference.json"
cp build/reference/qwen-reference.json "$output/qwen-reference.json"
cp build/release/metal-kernels.json "$output/metal-kernels.json"
for preset in release reference sanitize; do
  ruby bench/portable_log.rb "build/$preset/Testing/Temporary/LastTest.log" > "$output/$preset-tests.txt"
done
if rg -i 'warning:' "$output/verification.txt" "$output/"*-tests.txt; then
  printf 'Acceptance logs have warnings; fix the cause before benchmarking.\n' >&2; exit 1
fi
# Attempt the independent Metal reference even when native GPU tests were blocked;
# it saves the actual failure reason before any missing comparison is claimed.
reference_status=0
if [[ "$verification_status" == 0 ]]; then
  cp build/release/metal-reference.json "$output/metal-reference.json"
else
  .venv/bin/python tools/metal_reference.py --engine build/release/llm \
    --model models/qwen2.5-0.5b-instruct --cpu-report build/reference/qwen-reference.json \
    --output "$output/metal-reference.json" 2>&1 | ruby bench/portable_log.rb > "$output/metal-reference-log.txt" || reference_status=$?
fi
printf '%s\n' "$reference_status" > "$output/metal-reference-exit-code.txt"
ruby bench/measure_milestone3.rb "$output" | tee "$output/measurement.txt"
# A real frame capture is required before milestone-3 profiling is complete.
capture_status=0
if [[ "$verification_status" == 0 && "$reference_status" == 0 ]]; then
  mkdir -p .cache/metal-captures
  trace=".cache/metal-captures/$(basename "$output").gputrace"
  MTL_CAPTURE_ENABLED=1 LLM_METAL_CAPTURE="$trace" build/release/llm logits \
    --backend metal --model models/qwen2.5-0.5b-instruct --ids "$output/qwen-short-prompt.json" \
    --output .cache/metal-captures/logits.f32 > "$output/capture-log.txt" 2>&1 || capture_status=$?
  if [[ "$capture_status" == 0 ]]; then printf '%s\n' "$trace" > "$output/capture-path.txt"; fi
else
  capture_status=1
  printf 'Not captured: Metal acceptance checks have not passed.\n' > "$output/capture-log.txt"
fi
printf '%s\n' "$capture_status" > "$output/capture-exit-code.txt"
if [[ "$capture_status" == 0 ]]; then
  ruby bench/inspect_metal_capture.rb "$output" > "$output/capture-inspection.txt"
fi
ruby bench/summarize_milestone3.rb "$output"
xcrun swiftc -module-cache-path .cache/swift bench/chart_milestone3.swift -o .cache/chart-milestone3
.cache/chart-milestone3 "$output"
printf 'Saved evidence to %s. GPU acceptance/profiling may remain blocked; see summary.json.\n' "$output"
[[ "$verification_status" == 0 && "$reference_status" == 0 && "$capture_status" == 0 ]]
