# Build log

## November 18, 2026 — Qwen CPU chat and KV caching

The engine now loads the pinned BF16 Qwen2.5-0.5B-Instruct checkpoint into F32 and
runs its RMSNorm, RoPE, SwiGLU and grouped-query attention on CPU. Qwen and GPT-2
both have request-owned KV caches. Chat streams token bytes, keeps history across
turns, supports reset and seeded temperature/top-k/top-p sampling, and treats typed
control-token spellings as ordinary text.

| Before milestone 2 | After |
| --- | --- |
| GPT-2 completion only, with full-prefix recomputation for every output token. | GPT-2 and Qwen reuse per-layer KV state; the benchmark compares the same token workloads with cache enabled and disabled. |
| F32 mapped weights only. | BF16 expands exactly into owned F32 storage; F32 weights still use validated mapped byte views. Peak RSS includes the conversion period. |
| Greedy raw completion, no role-aware conversation. | Text-only Qwen chat with explicit template control IDs, deterministic sampling, persistent history and streaming. |
| Literal control markers were recognized by the raw tokenizer. | Chat content bypasses all added-token recognition, with native and actual-command injection tests. Raw interfaces remain available for experiments. |

Measured on the Apple M5 MacBook Air with 24 GB memory and macOS 27.2, using one
engine thread, F32 weights/activations/cache, F64 reductions and no quantization.
Each case has one prompt-forward warmup and three repetitions. Rates and
first-token times below are medians; RSS is the process peak.

| Model / mode | Prompt / output tokens | Overall tokens/s | First token (ms) | Decode tokens/s | Peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPT-2 uncached | 5 / 8 | 5.75 | 116.26 | 5.49 | 494.0 |
| GPT-2 cached | 5 / 8 | 16.96 | 116.35 | 19.70 | 491.5 |
| GPT-2 uncached | 512 / 128 | 0.0825 | 10422.87 | 0.0824 | 608.5 |
| GPT-2 cached | 512 / 128 | 7.02 | 10415.26 | 16.24 | 600.6 |
| Qwen2.5-0.5B-Instruct cached | 47 / 64 | 1.44 | 15600.57 | 2.19 | 2869.3 |

GPT-2 caching improves overall throughput by **2.95×** on the short workload and
**85.11×** on the long workload, using unrounded medians. Cached and uncached
generated IDs are identical. The first-token cost remains dominated by prefill;
caching helps subsequent generation. GPT-2 uses revision
`607a30d783dfa663caf39e06633721c8d4cfcd7e`; Qwen's revision is recorded below.
Samples and observed ranges are retained in
[metadata.json](bench/results/milestone2/metadata.json).

Verification passed: **284 native checks**, **51,810,176 Qwen logits** across
**6 prompts** including **272 tokens**, **82 normal** and **82 plain-text**
tokenizer cases, and the unchanged **5,628,784-logit GPT-2 regression suite**.
Qwen's maximum absolute logit difference is **0.000675201416**, within the fixed
`0.001 + 0.0001*abs(HF)` bound on every tested logit. Cached/full/HF greedy output,
fixed-seed sampling, actual-command marker safety, streaming, reset and both EOS
IDs pass. The clean Release build has **zero warnings**; ASan/UBSan and real-model
sanitizer smoke tests pass. Evidence: [summary](bench/results/milestone2/summary.json),
[Qwen report](bench/results/milestone2/qwen-reference.json), and
[full test log](bench/results/milestone2/verification.txt).

The pinned checkpoint is `Qwen/Qwen2.5-0.5B-Instruct`, revision
`7ae557604adf67be50417f59c2c2f167def9a775`. The official repository is ungated; its
card and retained LICENSE identify Apache-2.0. All assets and the license text
are SHA-256 pinned in `tools/qwen2-manifest.json`.

The earlier GPT-2 F32/F64 caveat is unchanged and retained in both reference
reports. No Qwen tolerance was relaxed and no input was dropped. During validation,
the stricter streaming test exposed a Python buffered-read issue: a one-byte read
held additional bytes that `communicate()` then missed. The harness uses an
unbuffered pipe now. The first failed test log is retained alongside the final
verification evidence; this was an I/O-test issue, not a logit discrepancy.

Reproduce all checks, measurements, summary and PNG with
`bash bench/milestone2.sh`. The script writes to a fresh run directory; selected
results live in `bench/results/milestone2/`. It records hardware, exact model
revision, precision, prompts/output lengths, commands and source hashes. Loading
and tokenization are excluded from first-token timing. RSS is the process high-water
mark, including the BF16 conversion peak. No thermal, Metal, 8B or llama.cpp speed
claim is made.

The historical/current uncached-code diagnostic is separately rerunnable with
`ruby bench/recheck_milestone1.rb bench/results/milestone2`, after the main driver
has finished. It builds the original milestone-1 commit under the ignored cache,
then alternates original/current/current/original runs on the same host. It reads
Git history without changing it and saves the raw samples and build evidence.
That check measured **5.696 tokens/s** for the original milestone-1 code and
**5.697 tokens/s** for the current uncached code, over **six samples each**, with
identical generated IDs. It does not reproduce a code-induced slowdown. The
historical milestone-1 result of **11.23 tokens/s** remains in the record, and its
difference from this session has no established cause. Power and temperature were
not controlled or measured. Raw data:
[milestone1-recheck.json](bench/results/milestone2/milestone1-recheck.json).

![CPU cache comparison from measured JSON](bench/results/milestone2/cpu-cache.png)

Suggested 25-second recording: show the chat command with `--system 'Be concise.'`,
`--prompt 'Say hello.'` and `--max-new-tokens 8`; capture the streamed response.
Then show the PASS summary and the cache comparison chart. The demo prompt differs
from the measurement prompt, so label the chart's workload separately. This is a
recording suggestion, not a claim that a demo was recorded or published.

Suggested factual post: “My C++ engine now runs Qwen2.5 CPU chat and passes over
51 million logit comparisons against Hugging Face. On my M5 Air, GPT-2 KV caching
raises overall throughput from 0.0825 to 7.02 tokens/sec for a 512-token prompt and
128 output tokens. Qwen's recorded 47/64-token workload runs at 1.44 tokens/sec.
Codex wrote the code and tests; I directed the scope, and my review is in progress.
Raw results and limitations are documented.” Nothing has been published.

Codex wrote the implementation and tests. Ashwathram directed the scope and chose
build-first; his review is in progress. Hands-on changes and quizzes remain
pending. Nothing was committed, pushed, merged, published or sent externally by
Codex.

## November 5, 2026 — GPT-2 CPU ready for review

GPT-2 now generates greedy completions with a C++ engine that implements the
mapped loader, byte-level BPE, and transformer arithmetic independently. Reference
libraries run only in the testing tool. Ashwathram's review and hands-on extension
remain pending. Milestone 2 had not started at this historical checkpoint.

| Before this session's fixes | After |
| --- | --- |
| The pinned checkpoint was rejected because its payload was unaligned for typed float pointers. | Mapped byte views load it safely without copying the weights; regression tests cover unaligned headers. |
| A short-only reference suite missed long-input numerical sensitivity. | The extended suite checks every logit against HF F64, retains the original short HF F32 checks, and reports the supplementary long HF F32 discrepancy explicitly. |
| Reference dependencies, reproducible measurement, and review documentation were unfinished. | Setup and full tests pass; pinned assets, raw benchmark evidence, a generated chart, CI configuration, and the morning review packet are present. |

Measured result: **11.23 tokens/sec** overall median, **59.48 ms** median first
token, **10.72 tokens/sec** median subsequent-token rate, and **486.6 MiB** peak
process RSS. The measured overall range was **11.22–11.24 tokens/sec**. This is a
baseline, not a speedup or a comparison with another engine.

Conditions: Apple M5 MacBook Air, 24 GB memory, macOS 27.2; release build, one
engine thread, F32 weights/activations with F64 reductions, no quantization or KV
cache. Prompt: `The capital of France is` (five tokens), eight generated tokens,
one prompt-forward warmup, three repetitions. Loading and tokenization are excluded
from generation timings. No thermal soak or temperature/power measurements were made.
Checkpoint: `openai-community/gpt2`, revision
`607a30d783dfa663caf39e06633721c8d4cfcd7e`, MIT licensed.

Correctness: **56** tokenizer cases and **5,628,784** logits across **six** scenarios.
The fixed tolerance is `0.001 + 0.0001*abs(reference)`. All full-suite comparisons
against HF eager CPU F64 pass; maximum absolute error is **0.000501421** and the
largest error consumes **0.332167** of its allowed bound. Greedy continuations
agree with both HF F32 and F64. The original five short HF F32 cases also pass.

The 64-token repetitive case has **one** supplementary HF F32 tolerance violation;
its maximum absolute difference is **0.002826691**. HF F32 differs from HF F64 by
up to **0.002750207** on that input. We changed the full-suite oracle to wider
precision after diagnosing this, kept the original tolerance and short checks,
and kept the long discrepancy in the report. This is not a claim that the engine
matches HF F32 within that tolerance on every prompt.

![Reference error chart generated by the benchmark script](bench/results/milestone1/reference.png)

Reproduce with `bash bench/run.sh`. The script rebuilds, verifies the pinned
checkpoint, runs reference tests, generates the PNG, and measures the CPU engine
sequentially. Evidence: [reference report](bench/results/milestone1/reference.json),
[raw CPU samples](bench/results/milestone1/cpu.json), and
[metadata with source hashes](bench/results/milestone1/metadata.json).

Suggested 25-second screen recording: show the generation command from README,
run the tokenizer on a Unicode prompt, then show the reference PASS line and the
benchmark summary. End on the numerical chart. Display the F32-storage/F64-reduction
policy; do not suggest the short run proves sustained performance. This is a
recording suggestion, not a claim that a demo GIF has been recorded.

Suggested factual post: “My GPT-2 CPU engine now passes full-logit checks against
a high-precision Hugging Face reference. On my M5 Air, the fixed short workload
runs at 11.23 tokens/sec. Codex wrote the implementation and tests; I directed the
scope, and my code review and hands-on extension are next. Raw data and the F32
reference caveat are documented.” Nothing has been published or pushed.
