# Build log

## November 19, 2026 — Q4 decode unpacking optimization

The new block matvec reads paired packed bytes, dequantizes four weights per lane
into FP32 registers and shares input fragments across two output rows. The
original partial-block path, FP16/F32 kernels and prefill matmul are retained.
Codex wrote the change and tests under Ashwathram's direction; his review and
hands-on implementation remain pending.

**Power limitation:** `pmset` reported Battery Power with Low Power Mode off
throughout this session's measurements. The requested AC condition was not met.
These are matched battery before/after runs, separate from the older AC table.
No power setting was changed and no thermal throttling is claimed.

| Model | Prompt/output | Before decode tok/s | After decode tok/s | Speedup | llama.cpp rerun decode tok/s | After total tok/s |
|---|---:|---:|---:|---:|---:|---:|
| Qwen 0.5B | 47/64 | 89.316 | 222.186 | 2.488x | 273.996 | 176.077 |
| Qwen 0.5B | 512/128 | 85.013 | 196.658 | 2.313x | 222.557 | 80.010 |
| Qwen 7B | 47/64 | 7.251 | 23.550 | 3.248x | 27.557 | 15.973 |
| Qwen 7B | 512/128 | 7.145 | 20.815 | 2.913x | 24.108 | 6.187 |

For 7B at 47/64, decode improved **3.248×**, from
**7.251 to 23.550 tok/s**. llama.cpp reran at
**27.557 tok/s**, leaving a **1.17×** decode gap.
The before llama.cpp measurement was 27.502 tok/s.
The corresponding engine total rates are 6.386 and
15.973 tok/s. All four measured decode workloads improve;
all before/after greedy output sequences agree.

The pre-change real 7B decode diagnostic assigns 136.738 ms of summed GPU time
to matvec, reading 3,977,035,776 Q4 matrix bytes per token at 29.085 GB/s useful
weight bandwidth. FP16 reads 14,140,571,648 bytes at 95.041 GB/s. The optimized
Q4 matvec takes 40.958 ms at 97.101 GB/s. This is useful-payload bandwidth, not
a physical DRAM-counter result. Profiling serializes actual dispatches; normal
throughput is measured with profiling disabled. Full per-kernel tables and the
threadgroup experiment are in DESIGN.md and the evidence directory.

Validation: `bash tools/test_all.sh` passes, the clean build and acceptance logs
have zero warnings, and both 7B FP16/Q4 reference suites pass at their original
tolerances. All 140 original packed cases plus 168 added boundary/offset/guard
checks pass. Fresh per-tensor audits confirm byte-identical Q4 payloads between
both engines. No model, precision policy, prompt ID or output count changed.

Hardware: Apple M5 MacBook Air, 24 GB, macOS 27.2. Checkpoints and revisions are
unchanged from milestone 4: Qwen2.5-0.5B-Instruct
`7ae557604adf67be50417f59c2c2f167def9a775` and Qwen2.5-7B-Instruct
`a09a35458c702b33eeacc393d103063234e8bc28`, Apache-2.0. Group-32 Q4_0,
signed FP16 scales, all rank-two weights quantized, F32 norms/biases and KV.
The baseline is llama.cpp `b1b770d90d94cad9e9ea5b993bdbc383a522fb28`.
Three-repeat medians exclude loading/tokenization; the documented warmup,
EOS and sampling-timer differences are retained. Runs are sequential with no
controlled thermal cooldown. No new perplexity or sustained-speed result is
claimed for this optimization; the earlier results below remain historical.

![Q4 decode before and after](bench/results/perf-q4/decode.png)

Evidence: [summary](bench/results/perf-q4/summary.json),
[audit](bench/results/perf-q4/audit.json), and
[raw run metadata](bench/results/perf-q4/after/metadata.json).
Rerun the original/optimized sources with `bash bench/perf_q4.sh before|after`
(explicit `--battery` for this session's conditions), then
`ruby bench/summarize_perf_q4.rb` and `ruby bench/audit_perf_q4.rb`.
Generate the PNG with `bench/chart_perf_q4.swift`, which reads recorded JSON.

Suggested 25-second recording: show the before/after chart for five seconds,
run the README's 7B greedy chat command, then show the measured decode row and
passing audit. Keep the Battery Power label visible. This is a recording plan,
not a claim that a video has been recorded or published.

Suggested factual post: “I directed a Q4 decode optimization with Codex on my
M5 Air. On the fixed 7B 47/64 workload, decode went from 7.251 to
23.550 tok/s; llama.cpp measured 27.557. The packed weights match byte
for byte. Tests pass at the original tolerances. These runs were on battery,
and AC verification is still pending. Codex wrote the implementation and tests;
I am studying the components.” Nothing has been published or pushed.

## November 19, 2026 — verified Q4 and the 7B run

The original C++ converter and Metal kernels now run Qwen2.5-7B-Instruct
(7,615,616,512 parameters) on the 24 GB M5 MacBook Air. Q4_0 uses groups of
32 with signed FP16 scales, 4.5 effective bits per matrix weight, and F32
norms/biases, activations and KV cache. The pinned checkpoint is Apache-2.0;
this is not an 8B checkpoint claim.

At 47 prompt / 64 output tokens, FP16 measured
5.933 total tokens/s and
14.298 GiB peak physical footprint.
Q4 measured **6.272 tokens/s** and **4.093 GiB**:
1.06x the measured throughput and 71.4% less
peak footprint for this workload. llama.cpp measured **25.851
tokens/s** with identical Q4 tensor payloads; the custom engine is slower.
All rows and both memory counters are in the
[benchmark table](bench/results/milestone4/benchmark-table.md).

| Model | FP16 perplexity | Q4_0 perplexity | Change |
|---|---:|---:|---:|
| Qwen2.5-0.5B | 21.4581 | 25.2335 | +17.59% |
| Qwen2.5-7B | 13.2542 | 13.5522 | +2.25% |

Quality uses the pinned WikiText-2 excerpt with 2,040 targets in independent
256-token windows, not the complete dataset. FP16 is the unquantized baseline;
both quantizers consume the same FP16 intermediate. An early direct-BF16
conversion produced different zero-scale embedding blocks; the diagnostic is
retained and the accepted per-tensor byte audits all pass. Baseline token 128247
metadata is explicitly normalized to the classification its pinned loader
applies automatically; weights, strings and merges remain unchanged and exact
benchmark input IDs must match.

The continuous Q4 run lasted **602.7 seconds**. Its first
interval measured **6.196 total tokens/s**, and its last
**6.270 total tokens/s**. Initial means the first minute of
this run after preceding benchmarks, not a cold laptop. Every observation was
on AC with Low Power Mode off. No temperature/GPU-clock telemetry was collected;
no thermal throttling claim follows from these rates or from `pmset` alone.

![Q4 speed, memory, quality and sustained run](bench/results/milestone4/quantization.png)

Reproduce: `bash bench/milestone4.sh`. The script records hardware, power,
exact checkpoint/revision, quantization, token IDs/lengths, raw samples,
source/binary hashes, package versions, loss windows and baseline commands.
The clean build and full regression run pass with zero warnings, including all
original cases and 140 new packed Metal comparisons at unchanged bounds.
See [the audit summary](bench/results/milestone4/summary.json),
[metadata](bench/results/milestone4/metadata.json) and
[soak summary](bench/results/milestone4/soak-summary.json).

Suggested 20–30 second recording: show the pinned 7B model and Q4 manifest;
run the README single-turn Metal chat command; then show the measured FP16/Q4
and llama.cpp rows and the sustained-run chart. Use the saved measurements
as labels, not a new unlabeled live speed claim. No recording is claimed made.

Suggested factual post: “Codex built a C++20/Metal Qwen2.5 engine under my
direction. The 7,615,616,512-parameter Q4 model measured 6.272
tokens/s and 4.093 GiB peak footprint at 47/64 on my M5 Air.
llama.cpp was faster at 25.851 tokens/s. Tests pass; my code
review is in progress.”

## November 19, 2026 — direct Metal Qwen verified on the M5

The complete milestone-3 machine acceptance command now passes. The previous
execution environment could compile shaders but could not expose the GPU; this
session ran the existing corrected backend on the real M5. The first external
RoPE failure and its fix remain documented in DESIGN and LEARNING. No tolerance
was loosened and no case was removed.

The first overnight driver passed numerical checks and measurements but failed
the expanded warning audit because urllib3 required OpenSSL and Apple's Python
used LibreSSL. Reference setup now uses checksum-pinned Python 3.12.12 with
OpenSSL 3.5.4 inside the repository. Existing ML package pins are unchanged; the
new runtime's setuptools dependency is pinned. The entire driver was rerun.

The clean build and full acceptance log contain **zero warnings**. All **331 native CPU checks**,
both HF suites, sanitizers and real-checkpoint smoke tests pass. GPU acceptance
passes **104 native comparison cases** and **519469184 logit comparisons**
across **35 full/chunked/last-row checks**, with zero violations and zero argmax
mismatches. These totals include repeated comparisons against CPU and HF, not
that many distinct logits. Maximum absolute model error is **0.000622272491455**.
All **3 greedy continuations** agree across CPU, cached/uncached Metal and HF.

| Before | After |
| --- | --- |
| Metal acceptance and measurements blocked in the earlier execution environment. | Full GPU acceptance passes on the M5, with measured CPU/Metal workloads and a real prefill capture. |
| Independent CPU/GPU trigonometry differed at large RoPE positions. | Shared host coefficients preserve the CPU formula; the original large-offset Q/K fixtures pass with zero error. |
| Only CPU throughput was reportable. | Both backends produce identical fixed-length greedy IDs and have recorded timings under the same power conditions. |

| Model/backend | Prompt/output | Overall tokens/s | First token (ms) | Decode tokens/s |
| --- | ---: | ---: | ---: | ---: |
| gpt2-short-uncached-cpu | 5/8 | 11.2819 | 59.24 | 10.7716 |
| qwen-short-cpu | 47/64 | 2.9093 | 7776.00 | 4.4281 |
| qwen-short-metal | 47/64 | 53.2908 | 68.05 | 55.6076 |
| qwen-long-cpu | 512/128 | 1.1055 | 85845.94 | 4.2494 |
| qwen-long-metal | 512/128 | 40.7439 | 781.21 | 53.8012 |

Conditions: Apple M5 MacBook Air, 24 GB, macOS 27.2, AC power, Low Power Mode off
at every observation. Qwen2.5-0.5B-Instruct revision
`7ae557604adf67be50417f59c2c2f167def9a775`, BF16 expanded to F32, no quantization,
F64 CPU reductions and F32 Metal reductions. Each workload uses one prompt warmup
and three measured repeats. Loading/tokenization are excluded. First-token time
includes prefill; decode rate covers subsequent tokens. These short runs do not
establish thermal behavior.

![CPU versus Metal throughput](bench/results/milestone3/cpu-metal.png)

Rerun with `bash bench/milestone3.sh`. The selected raw evidence, power observations,
model revisions, source/binary hashes and per-kernel table are under
`bench/results/milestone3/`. GPU microbenchmarks use isolated warmed dispatches;
they are not timings extracted from full inference. The programmatic capture
bundle is retained in the ignored cache with a committed integrity inventory.
No Xcode GUI review is claimed. Earlier blocked evidence is preserved under
`bench/results/milestone3-blocked-20261118/`.

Suggested 25-second recording: run the GPU single-turn “Say hello” demo, show the
full PASS line, then display the CPU/Metal chart and its prompt/output lengths.
This is a recording suggestion; nothing was recorded or published.

Suggested factual post: “My C++ Qwen backend now passes the full CPU/Metal/Hugging
Face checks on my M5 Air. The measured CPU and GPU workloads use identical prompt
and output IDs, with power conditions and raw timings recorded. Codex wrote the
implementation and tests; my review is in progress.” Use the table's measured
rates if adding numbers to the post.

Ashwathram's review, exercises and quizzes remain pending. Part A authorizes a
local milestone-3 commit only; no merge or push. Milestone 4 follows only after
this evidence is committed.

## November 18, 2026 — Metal implementation compiled; GPU acceptance blocked

Milestone 3 is **not complete**. Codex implemented the direct metal-cpp Qwen path,
its kernels, private GPU KV cache, validation suite and measurement driver. CPU
remains the default. The shader compiler and host build work, but this execution
environment returns no Metal device. No GPU kernel, logit comparison, greedy
sequence, performance result or frame capture has been verified here.

| Before this session | Current result |
| --- | --- |
| CPU-only engine implementation. | An explicit Qwen Metal implementation compiles; GPU execution is blocked and must not be advertised as working. |
| CPU-owned BF16 expansion only. | A checked allocation callback expands weights directly into shared Metal storage; CPU ownership/lifetime tests pass under sanitizers. |
| No backend selector or device-specific cache. | `--backend cpu|metal`, GPU-private cache growth, and clear unsupported-model/device errors; no silent fallback. |
| Historical benchmarks lacked power records. | Preflight and per-workload power outputs are retained; the old GPT-2 workload is rerun without inferring a cause for historical variation. |

Verification: clean Release build with **zero warnings**, **298 native CPU checks**,
both unchanged HF reference suites, CPU ASan/UBSan and real-checkpoint sanitizer
smoke tests pass. Qwen still passes **51,810,176** logit comparisons with maximum
absolute error **0.000675201416**; GPT-2 still passes **5,628,784** comparisons with
maximum error **0.000501421**. The historical supplementary GPT-2 F32 discrepancy
remains documented. No tolerance or input was dropped. The full
`bash tools/test_all.sh` returns nonzero when native Metal validation reaches the
unavailable device; this is a blocked acceptance result, not an all-tests pass.

Conditions: Apple M5 MacBook Air, 24 GB, macOS 27.2; one CPU engine thread, F32
storage/cache, F64 CPU reductions, no quantization. Qwen expands the pinned BF16
checkpoint. Preflight reports AC Power and Low Power Mode 0, with a battery-detail
line also saying discharging; the later benchmark captures report AC and charging.
Raw observations are retained without a power or thermal diagnosis. Timings exclude
loading/tokenization and use one prompt warmup plus three repetitions.

GPT-2 uncached 5/8 measures **11.2458 tokens/s**, close to the historical
**11.2291 tokens/s** (the published 11.23). It reproduces that performance level,
not the exact rounded median. Prompt and generated IDs match the historical run.
The historical/current timing difference does not establish a cause: milestone 1
recorded no power state. First-token time is **59.47 ms**. Qwen CPU at 47/64
measures **2.9381 tokens/s**, **7703.02 ms** first-token time and **4.4735 decode
tokens/s**. The 512/128 CPU run measures **1.1135 tokens/s**, **85384.62 ms** first-token time
and **4.2924 decode tokens/s**. The generated [summary](bench/results/milestone3-blocked-20261118/summary.md)
retains raw-sample links and blocked Metal rows.

| Model/backend | Prompt/output | Overall tokens/s | First token (ms) | Decode tokens/s |
| --- | ---: | ---: | ---: | ---: |
| GPT-2 CPU, uncached | 5/8 | 11.2458 | 59.47 | 10.7379 |
| Qwen CPU, cached | 47/64 | 2.9381 | 7703.02 | 4.4735 |
| Qwen Metal | 47/64 | Blocked | Blocked | Blocked |
| Qwen CPU, cached | 512/128 | 1.1135 | 85384.62 | 4.2924 |
| Qwen Metal | 512/128 | Blocked | Blocked | Blocked |

The [supplemental audit](bench/results/milestone3-blocked-20261118/audit.json) confirms the same
GPT-2 IDs, overlapping observed sample ranges and a **0.15%** difference between
current and historical medians. Reproduce the audit with
`ruby bench/audit_milestone3.rb bench/results/milestone3-blocked-20261118`. The audit establishes
evidence consistency; it does not mark GPU acceptance complete.

The rerunnable driver is `bash bench/milestone3.sh`, with selected evidence in
`bench/results/milestone3-blocked-20261118/`. It preserves failed GPU reports, metadata, model
revisions, exact prompt/output lengths, raw samples and power captures. GPU table
entries are blocked, not zero or estimated. Per-kernel timings and a real frame
capture must be collected and inspected before milestone 3 can be accepted.
The pinned models are unchanged: GPT-2 revision
`607a30d783dfa663caf39e06633721c8d4cfcd7e` and Qwen revision
`7ae557604adf67be50417f59c2c2f167def9a775`.

![Recorded CPU results and blocked GPU measurements](bench/results/milestone3-blocked-20261118/cpu-metal.png)

Suggested 25-second recording: show the clean-build result and CPU acceptance
summary, then the device-probe failure and the measured chart. Label Metal
“compiled, GPU validation pending.” This is a suggestion for an honest progress
update, not a recorded GPU demo. Nothing was recorded or published.

Suggested factual post: “I have a direct Metal Qwen backend compiled, but GPU
access is blocked in this execution environment, so I cannot claim it works yet.
CPU reference tests and sanitizers pass. The original GPT-2 workload now measures
11.25 tokens/sec under recorded power conditions, close to the earlier 11.23.
Codex wrote the implementation and tests; my review is in progress.”

Hands-on work, quiz answers and human review remain pending. No milestone-4 work,
Git metadata write, commit or push was performed by Codex.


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
