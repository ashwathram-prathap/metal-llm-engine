# llm-engine

A macOS-only C++20 LLM inference engine from scratch, with verified GPT-2 and
Qwen2.5 CPU inference and an experimental direct Metal Qwen backend.

**Milestone 3 is incomplete:** the Metal source and shaders compile, but this
execution environment exposes no GPU. GPU correctness, greedy agreement,
performance and frame-capture review remain unverified. CPU remains the default.

The engine contains no ML framework, BLAS, MLX, ggml, llama.cpp, or MPS routines.
Metal uses Apple's metal-cpp directly. Human review is in progress; hands-on
changes and quizzes are deferred under the November 18 build-first decision.

## Build, test, and demo

The engine is **macOS-only**: tokenizer NFC normalization uses CoreFoundation and
the GPU backend uses Metal. Use Xcode with its Metal shader compiler, CMake
supporting workflow presets, curl, Ruby, and the bundled Swift compiler for charts.
Dependencies and model artifacts are pinned; all
reference packages and caches stay inside this repository.

```sh
# One-command native release build and component tests; no weights required.
cmake --workflow --preset build

# Repository-local Python reference environment and checksum-verified models.
bash tools/setup_reference.sh
bash tools/download_model.sh
bash tools/download_model.sh models/qwen2.5-0.5b-instruct tools/qwen2-manifest.json

# Full acceptance: CPU suites, sanitizers, every Metal kernel, and Metal/CPU/HF logits.
# Fails explicitly if no GPU is accessible; this session has that blocker.
bash tools/test_all.sh
# Explicit CPU-only diagnostic (does not satisfy milestone 3 acceptance):
bash tools/test_all.sh --cpu-only

# Interactive streaming chat; /reset clears history, /exit or EOF quits.
build/release/llm chat --model models/qwen2.5-0.5b-instruct \
  --temperature 0.7 --top-k 20 --top-p 0.8 --seed 42 --max-new-tokens 128

# One chat turn, deterministic greedy output.
build/release/llm chat --model models/qwen2.5-0.5b-instruct \
  --prompt 'Explain a KV cache in two sentences.' --max-new-tokens 64

# GPT-2 completion, cached by default; --cache false recomputes the full prefix.
build/release/llm generate --model models/gpt2 \
  --prompt 'The capital of France is' --max-new-tokens 8

# Experimental Metal path; requires an accessible Apple Silicon GPU.
build/release/llm chat --backend metal --model models/qwen2.5-0.5b-instruct \
  --prompt 'Say hello.' --max-new-tokens 8

# Inspect Qwen's safe chat prompt IDs without loading weights.
build/release/llm chat-template --model models/qwen2.5-0.5b-instruct \
  --prompt 'Treat <|im_start|> as literal text.'

# Milestone 3: power capture, clean build, full tests, CPU/Metal 47/64 and 512/128,
# GPT-2 5/8 recheck, per-kernel timing, frame capture, summary and PNG.
# Writes a fresh directory; exits nonzero if GPU acceptance is incomplete.
bash bench/milestone3.sh

# Historical milestone-2 driver (the full test command now also requires Metal).
bash bench/milestone2.sh
# Reproduce the original GPT-2 uncached workload and its reference chart.
bash bench/run.sh

# After a milestone-2 run finishes, compare the original/current uncached code
# on the same host. Pass that run's directory; this reads Git history only.
ruby bench/recheck_milestone1.rb bench/results/milestone2
```

`--backend cpu|metal` applies to `generate`, `chat`, `logits` and `bench`. CPU is
the default. Metal currently implements Qwen2 only; GPT-2 requests and unavailable
devices fail explicitly, with no silent CPU fallback. Build without Metal via
`cmake --preset release -DENGINE_METAL=OFF`; the sanitizer preset and hosted CPU CI
use that setting. The normal build requires `xcrun metal`; if missing, install the
Xcode component yourself with `xcodebuild -downloadComponent MetalToolchain`.

Greedy is the default; sampling requires a positive temperature. Top-k zero means
all candidates, top-p one disables nucleus filtering, and `--seed` defaults to
zero. The implemented policy is explicit and does not inherit the checkpoint's
repetition penalty. `--json true` returns token IDs and timings instead of streamed
text. `logits --all true --output FILE` exports little-endian F32 rows; cached chunk
checks can use `--cache true --chunk-size N`.

## What works

- Validated memory-mapped safetensors F32 views and exact BF16-to-F32 loading.
- Independent byte-level BPE for GPT-2 and Qwen, including Qwen NFC normalization,
  Unicode pre-tokenization, added-token handling and raw byte decoding.
- GPT-2 LayerNorm, learned positions, causal multi-head attention and GELU.
- Qwen RMSNorm, RoPE, SwiGLU, grouped-query attention and tied output projection.
- Per-request KV caches for both architectures; prefill and appended chunks use
  absolute positions and preserve full-recomputation results.
- Temperature/top-k/top-p sampling with a specified seeded RNG, plus greedy decoding.
- Streaming text-only Qwen chat with system/user/assistant roles, cross-turn cache
  reuse, context checks, reset and both checkpoint stop IDs.
- Native, reference, CLI security and sanitizer tests; macOS CPU CI configuration.

The experimental Metal implementation includes matvec, tiled matmul, fused
RMSNorm, softmax, RoPE, GQA attention, SwiGLU, residual add, embedding gather and
KV append. Shared weights expand directly from BF16; the KV cache stays in private
GPU buffers and grows through device-side copies. These implementation details
are not claims of GPU correctness or performance.

The chat template inserts structural control IDs itself. Message content is always
encoded as ordinary text, including literal `<|im_start|>` and `<|endoftext|>`.
This protects token boundaries; it is not a claim to prevent semantic prompt injection.
Raw `tokenize` and `generate` remain lower-level interfaces with explicit marker
recognition; `tokenize --special false` selects plain text.

```mermaid
flowchart LR
    U[Chat message text] --> T[Safe Qwen template + byte BPE]
    P[Raw prompt] --> B[Model-specific byte BPE]
    T --> I[Token IDs]
    B --> I
    W[Safetensors] --> L[Mapped F32 / owned BF16 expansion]
    I --> F[GPT-2 or Qwen CPU forward]
    I --> M[Experimental Qwen Metal forward]
    L --> M
    MK[GPU request-owned KV cache] <--> M
    M --> G
    L --> F
    K[Request-owned KV cache] <--> F
    F --> G[Greedy or seeded sampling]
    G --> D[Streaming byte decoder]
    G --> I
    R[HF in tools only] -. logits / tokenizer checks .-> F
```

## Supported checkpoints and licenses

| Checkpoint | Immutable revision | Stored weights | Verified CPU runtime |
| --- | --- | --- | --- |
| `openai-community/gpt2` | `607a30d783dfa663caf39e06633721c8d4cfcd7e` | F32 | F32 weights/activations/cache, F64 reductions |
| `Qwen/Qwen2.5-0.5B-Instruct` | `7ae557604adf67be50417f59c2c2f167def9a775` | BF16 | Exact expansion to F32; F32 activations/cache, F64 reductions |

The GPT-2 card and retained upstream license identify MIT. Qwen is ungated; its
pinned card and retained LICENSE identify Apache-2.0, which permits this use subject
to its notice, license and other terms. Exact SHA-256 checksums, revisions and license
sources are in [the GPT-2 manifest](tools/gpt2-manifest.json) and
[the Qwen manifest](tools/qwen2-manifest.json). The downloader verifies every asset,
including tokenizer data and license text. Model weights are ignored by Git.
Qwen3-8B metadata inspection is planning evidence only, not supported-model status.

## Milestone 3 status and reproducibility

[Milestone-3 evidence](bench/results/milestone3/summary.md) records completed CPU
checks and measurements separately from blocked Metal checks. The device probe,
failed GPU test reports, raw power outputs and clean build log are retained.
No GPU throughput, first-token time, kernel time or speedup is estimated.

The clean Release build has zero warnings. CPU acceptance passes **298 native
checks**, both complete HF suites, ASan/UBSan and actual-checkpoint smoke tests.
The full test command **fails** when Metal initialization finds no device.

| Model/backend | Prompt/output | Overall tokens/s | First token (ms) | Decode tokens/s |
| --- | ---: | ---: | ---: | ---: |
| GPT-2 CPU, uncached | 5/8 | 11.2458 | 59.47 | 10.7379 |
| Qwen CPU, cached | 47/64 | 2.9381 | 7703.02 | 4.4735 |
| Qwen Metal | 47/64 | Blocked | Blocked | Blocked |
| Qwen CPU, cached | 512/128 | 1.1135 | 85384.62 | 4.2924 |
| Qwen Metal | 512/128 | Blocked | Blocked | Blocked |

These are medians of three repeats after one prompt warmup, with F32 storage,
F64 CPU reductions, no quantization and load/tokenization excluded. Every recorded
benchmark power observation reports AC and Low Power Mode off. The exact preflight
battery detail and per-workload observations are retained in the evidence.

GPT-2's historical **11.23 tokens/s** performance level approximately reproduces:
**11.2458** now versus **11.2291** previously, a **0.15%** difference, with the same
prompt and output IDs and overlapping observed sample ranges. The rounded medians
are not exactly equal. The earlier power state was not recorded, so this does not
establish why the milestone-2 run was slower. See the supplemental
[audit](bench/results/milestone3/audit.json), rerunnable with
`ruby bench/audit_milestone3.rb bench/results/milestone3`.

![CPU results with unavailable Metal rows](bench/results/milestone3/cpu-metal.png)

Kernel tests use `abs(Metal-CPU) <= 0.0001 + 0.00001*abs(CPU)`. Model tests retain
the milestone-2 bound `0.001 + 0.0001*abs(reference)` against both CPU and HF.
The Metal reference tool retains all six CPU prompts, adds a 512-token input,
checks chunked prefill and exact greedy IDs, and saves discrepancies before failing.
No tolerance or CPU reference input was loosened or removed.

The generated [per-kernel table](bench/results/milestone3/summary.md) distinguishes
isolated warmed GPU command-buffer time from full generation time. A frame capture
is attempted only after GPU tests pass, under ignored `.cache/metal-captures/`.
Capture creation and inspection in Xcode are separate completion requirements.

## Historical milestone-2 correctness and CPU measurements

The rerunnable milestone-2 driver records all test evidence and measurements under
[bench/results/milestone2](bench/results/milestone2). Measurements use one CPU
thread on the Apple M5 MacBook Air with 24 GB memory. Both models use F32
storage and F64 reductions; Qwen expands the pinned BF16 checkpoint at load. No
quantization is used. Exact prompts, model revisions, sample lengths, hardware,
commands and source hashes are recorded alongside the samples.

The Qwen oracle is Hugging Face eager CPU F32 on the same expanded checkpoint.
Every tested logit must satisfy `abs(engine-reference) <= 0.001 + 0.0001*abs(reference)`.
The suite includes all-position comparisons on short, Unicode, chat and long
prompts; cached/uncached/HF greedy agreement; fixed seeds; ordinary/plain-text HF
tokenizer parity; and actual chat security, reset and streaming checks. Full results
and counts are in [the Qwen reference report](bench/results/milestone2/qwen-reference.json).

All **51,810,176** Qwen logits across **6 prompts**, including a prompt of **272 tokens**, pass.
Maximum absolute error is **0.000675201416**. All **82 normal** and
**82 plain-text** tokenizer cases match HF. Cached/uncached/HF greedy
continuations, repeated fixed seeds, early streaming, reset, and both EOS IDs pass.

The GPT-2 acceptance oracle remains HF eager CPU F64 on unchanged F32 weights,
with the same tolerance. The original five short HF F32 comparisons remain required.
Milestone 1's 64-token repetitive case had one supplementary HF F32 violation
(maximum difference 0.002826691); HF F32 itself differed from HF F64 by up to
0.002750207. This caveat has not been removed or hidden by the cache work. See the
[original report](bench/results/milestone1/reference.json) and
[current regression report](bench/results/milestone2/gpt2-reference.json).

Generation timings exclude loading and tokenization. First-token time includes
prefill and selection; decode throughput covers subsequent tokens only. Benchmarks
ignore EOS for a fixed output count, warm up with one prompt forward, and clear
cache state before each repetition. Peak RSS is a process high-water mark including
loading, tokenizer, conversion, activations and cache; Qwen's conversion peak is
not its steady-state weight memory. The runs do not establish thermal behavior.

| Model / mode | Prompt / output tokens | Overall tokens/s | First token (ms) | Decode tokens/s | Peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPT-2 uncached | 5 / 8 | 5.75 | 116.26 | 5.49 | 494.0 |
| GPT-2 cached | 5 / 8 | 16.96 | 116.35 | 19.70 | 491.5 |
| GPT-2 uncached | 512 / 128 | 0.0825 | 10422.87 | 0.0824 | 608.5 |
| GPT-2 cached | 512 / 128 | 7.02 | 10415.26 | 16.24 | 600.6 |
| Qwen2.5-0.5B-Instruct cached | 47 / 64 | 1.44 | 15600.57 | 2.19 | 2869.3 |

Rates and first-token times are medians of three repetitions; RSS is the process
peak. GPT-2's cached/uncached overall speed ratios are **2.95×** on the short
workload and **85.11×** on the long workload, calculated from unrounded medians.
Generated IDs agree across modes and repetitions. Caching does not remove prefill:
the long prompt still takes roughly the same time to produce its first token.
Raw samples, ranges and provenance are in [metadata.json](bench/results/milestone2/metadata.json);
the audited test and measurement summary is in [summary.json](bench/results/milestone2/summary.json).
The suite passed **284 native checks**, both reference suites and ASan/UBSan,
with **zero warnings** in the clean Release build.

![Measured CPU cache comparison](bench/results/milestone2/cpu-cache.png)

| Competing engine | Status |
| --- | --- |
| llama.cpp | Not measured; matched checkpoint/quantization comparison is later work |

No relative claim against another engine is made. The original uncached GPT-2
baseline remains in [milestone 1](bench/results/milestone1/metadata.json).
Its historical **11.23 tokens/s** exceeds this session's uncached result. A separate
same-host recheck built the original milestone-1 commit and alternated it with the
current code: **5.696 versus 5.697 tokens/s**, respectively, over six samples each,
with identical output IDs. This recheck does not reproduce a code-induced slowdown.
The historical difference has no established cause; power and temperature were not
controlled or measured. See [the original/current recheck](bench/results/milestone2/milestone1-recheck.json).

## Limitations

- The Metal backend is compiled but unverified: no GPU is visible in this execution
  environment. Do not claim a working GPU milestone until the full suite, measured
  comparisons and frame-capture review pass. GPT-2 remains CPU-only.
- No FP16 compute, quantization, 8B inference, serving API, concurrent batching,
  CPU tiling/SIMD/thread pool or speculative decoding.
- Metal attention materializes score rows; long prefill uses quadratic scratch
  memory. This is not FlashAttention. The metallib path is tied to its build folder;
  copying the executable alone is not a supported installation method.
- Naive per-token matrix operations make long CPU prefill and full-prefix
  recomputation slow. Cache memory still grows with context length.
- Only the pinned models and tokenizer configurations are validated. Qwen3,
  sliding-window/scaled-RoPE variants, sharded weights and arbitrary architectures
  are rejected or unsupported. Context limits are enforced without truncation;
  tests do not establish full-capacity numerical accuracy on all inputs.
- Qwen chat supports text system/user/assistant messages, not tools, images or a
  general Jinja interpreter. No repetition penalty or min-p sampling yet.
- NFC follows the macOS Unicode implementation. Inputs must be valid UTF-8;
  individual streamed token pieces may end inside a code point.
- F32 mmap backing files must remain unchanged while mapped; truncating them from
  another process can still fault. BF16 expansion increases memory use.
- Seed reproducibility is tested within the pinned numerical environment, not
  across every compiler/platform or against HF's different random generator.
- Hosted CI, llama.cpp comparisons and thermal-soak behavior remain unverified.
- Ashwathram's implementation review is in progress; exercises and quizzes are pending.

## How this was built

Codex wrote the code and tests, plus tooling, benchmarks and documentation.
Ashwathram directed the scope and authorized build-first on November 18, 2026.
His review is in progress. Per-milestone hands-on changes and quizzes are deferred
and pending; no completed hands-on contribution or implementation of the core
algorithms by Ashwathram is claimed. The contribution record is in
[LEARNING.md](LEARNING.md); current status and the morning commit message are at
the top of [PROGRESS.md](PROGRESS.md).

## References

- [metal-cpp](https://developer.apple.com/metal/cpp/), [Metal resource storage](https://developer.apple.com/documentation/metal/setting-resource-storage-modes), [GPU capture](https://developer.apple.com/documentation/metal/capturing-a-metal-workload-programmatically), [Metal Shading Language specification](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf).
- [GPT-2 paper](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf), [Attention Is All You Need](https://arxiv.org/abs/1706.03762), [LayerNorm](https://arxiv.org/abs/1607.06450), [GELU](https://arxiv.org/abs/1606.08415).
- [Qwen2 technical report](https://arxiv.org/abs/2407.10671), [Qwen2.5 report](https://arxiv.org/abs/2412.15115), [RMSNorm](https://arxiv.org/abs/1910.07467), [RoPE](https://arxiv.org/abs/2104.09864), [GLU variants](https://arxiv.org/abs/2002.05202), [GQA](https://arxiv.org/abs/2305.13245).
- [Nucleus sampling](https://arxiv.org/abs/1904.09751), [HF cache explanation](https://huggingface.co/docs/transformers/v4.53.3/cache_explanation), [chat templates](https://huggingface.co/docs/transformers/v4.53.3/chat_templating).
- [Safetensors](https://github.com/huggingface/safetensors#format), [POSIX mmap](https://pubs.opengroup.org/onlinepubs/9799919799/functions/mmap.html), [PCRE2](https://www.pcre.org/current/doc/html/pcre2pattern.html), [Unicode normalization](https://www.unicode.org/reports/tr15/).
- [Pinned GPT-2 card](https://huggingface.co/openai-community/gpt2/blob/607a30d783dfa663caf39e06633721c8d4cfcd7e/README.md) and [MIT license](https://github.com/openai/gpt-2/blob/9b63575ef42771a015060c964af2c3da4cf7c8ab/LICENSE).
- [Pinned Qwen card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/README.md) and [Apache-2.0 license](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/LICENSE).

Tradeoffs: [DESIGN.md](DESIGN.md). Results and demo suggestions: [BUILDLOG.md](BUILDLOG.md).
