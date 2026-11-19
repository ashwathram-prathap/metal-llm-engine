# llm-engine

A macOS-only C++20 inference engine from scratch: GPT-2 on CPU and Qwen2.5 up to
7,615,616,512 parameters on a direct Metal backend, with group-wise 4-bit weights.

**Milestones 3 and 4 pass machine verification.** The pinned 7B Q4 model runs on
this 24 GB fanless M5 MacBook Air. At 47 prompt / 64 output tokens it measured
6.272 total tokens/s and 4.093 GiB peak physical footprint.
llama.cpp measured 25.851 total tokens/s on the same checkpoint and
byte-identical Q4 tensor payloads. Full evidence and comparison caveats are below.
Codex wrote the code and tests; Ashwathram directed the work and his review is in
progress. Hands-on changes and quizzes remain pending.

The engine uses no PyTorch, BLAS, ggml, llama.cpp, MLX or MPS routines. Metal calls
Apple's metal-cpp directly. Python/HF are independent reference tools, and
llama.cpp is a benchmark baseline only.

## Build, test and demo

Requires Apple Silicon macOS, Xcode with its Metal compiler, CMake with workflow
presets, ripgrep, Ruby and Swift. Unicode NFC uses CoreFoundation. Dependencies,
reference packages and model artifacts are pinned. Weights and build artifacts
are ignored by Git. The reference setup downloads a checksum-pinned OpenSSL
Python into `tools/.bootstrap/`; `REFERENCE_PYTHON` can select another compatible
OpenSSL runtime.

```sh
# One-command Release build and native tests; no model needed.
cmake --workflow --preset build
bash tools/setup_reference.sh
bash tools/download_model.sh
bash tools/download_model.sh models/qwen2.5-0.5b-instruct tools/qwen2-manifest.json

# Full regression suite: CPU, HF, sanitizers, Metal and packed-weight checks.
bash tools/test_all.sh
# Explicitly narrower CPU diagnostic:
bash tools/test_all.sh --cpu-only

# Download the pinned large checkpoint and quantize with the original C++ tool.
bash tools/download_model.sh models/qwen2.5-7b-instruct tools/qwen7b-manifest.json
build/release/llm_quantize models/qwen2.5-7b-instruct \
  models/qwen2.5-7b-instruct-f16 f16
build/release/llm_quantize models/qwen2.5-7b-instruct-f16 \
  models/qwen2.5-7b-instruct-q4_0 q4_0

# Streaming GPU chat; /reset clears history and /exit quits.
build/release/llm chat --backend metal --model models/qwen2.5-7b-instruct-q4_0 \
  --temperature 0.7 --top-k 20 --top-p 0.8 --seed 42 --max-new-tokens 128

# Greedy single-turn demo.
build/release/llm chat --backend metal --model models/qwen2.5-7b-instruct-q4_0 \
  --prompt 'Explain the KV cache in transformer inference in two sentences.' --max-new-tokens 64
build/release/llm generate --model models/gpt2 \
  --prompt 'The capital of France is' --max-new-tokens 8

# Clean builds, full checks and reproducible evidence in fresh bench/runs folders.
bash bench/milestone3.sh
# Requires the recorded llama.cpp build (see tools/setup_llama_baseline.sh).
bash bench/milestone4.sh
```

The converter refuses an existing output file; omit its step after conversion.
Use `f16` with a separate destination for the unquantized FP16 weight baseline.
Milestone 4's driver includes the large-model reference checks, both models'
perplexity, both prompt sizes, the llama.cpp comparison and a ten-minute run.
The ordinary full test command always covers the small models and packed kernels;
it does not download the large checkpoint.

`--backend cpu|metal` applies to chat, generation, logits and benchmarks; CPU is
the default. There is no silent CPU fallback. The naive CPU packed path is a
correctness reference, not an optimized large-model engine. For a CPU-only build,
configure `cmake --preset release -DENGINE_METAL=OFF`. The macOS CI workflow runs
native CPU tests in Release and ASan/UBSan; no hosted CI run is claimed here.

## Architecture and features

```mermaid
flowchart LR
    P[Prompt or chat messages] --> T[Byte BPE and chat template]
    T --> I[Token IDs]
    W[Pinned safetensors shards] --> Q[C++ FP16 or group-wise Q4 converter]
    Q --> L[Validated packed safetensors]
    W --> F[F32 or BF16 loader for small models]
    L --> C[CPU reference with decoded weight views]
    L --> G[Shared Metal weight buffers]
    F --> C
    F --> G
    I --> C
    I --> M[Qwen Metal kernels]
    G --> M
    K[Request-owned GPU KV cache] <--> M
    C --> S[Greedy or seeded sampling]
    M --> S
    S --> D[Streaming byte decoder]
    S --> I
    H[Independent HF layer oracle] -. logit checks .-> M
```

- Memory-mapped safetensors, source-shard conversion, strict shape/offset checks,
  and an independent byte BPE tokenizer.
- GPT-2 LayerNorm/learned positions/GELU; Qwen RMSNorm/RoPE/SwiGLU/GQA.
- Request-owned KV caches, chunked absolute positions, seeded temperature/top-k/top-p,
  streaming chat, reset and context limits.
- Direct Metal matvec, tiled matmul, RMSNorm, softmax, RoPE, attention and auxiliary
  kernels. Q4 and FP16 weights decode inside embedding/linear kernels. F32
  activations/cache, private GPU KV buffers, shared immutable weights and no
  per-layer CPU readback.
- Q4_0 groups of 32: one signed FP16 scale plus 16 code bytes, **4.5 bits per
  matrix weight including scales**. Every matrix is quantized; norms/biases stay
  F32. This is scalar group quantization without calibration or mixed precision.

Chat content treats literal control markers as ordinary text, protecting template
boundaries. This does not prevent semantic prompt injection. Greedy is the default;
positive temperature enables sampling. `bench` continues through EOS for a fixed
output length. `logits --all true --output FILE` exports F32 logits, and
`--chunk-size N` tests cached suffixes.

## Supported models

| Checkpoint | Pinned revision | License | Verified runtime |
|---|---|---|---|
| `openai-community/gpt2` | `607a30d783dfa663caf39e06633721c8d4cfcd7e` | MIT | CPU F32 |
| `Qwen/Qwen2.5-0.5B-Instruct` | `7ae557604adf67be50417f59c2c2f167def9a775` | Apache-2.0 | CPU/Metal F32, FP16 and Q4_0 |
| `Qwen/Qwen2.5-7B-Instruct` | `a09a35458c702b33eeacc393d103063234e8bc28` | Apache-2.0 | Metal FP16/Q4_0; short CPU packed reference checks |

All are ungated. [GPT-2](tools/gpt2-manifest.json), [small Qwen](tools/qwen2-manifest.json)
and [7B Qwen](tools/qwen7b-manifest.json) manifests pin the model, tokenizer,
configuration and license checksums. The large model has exactly **7,615,616,512
parameters**. It is a 7B-class result; no 8B checkpoint or larger Qwen model is
claimed. The BF16 source is converted to FP16 for the unquantized large-model
baseline. Direct sharded runtime loading is not implemented.

## Correctness and measured results

The final clean build and full acceptance logs contain **zero warnings**. The
original CPU/HF, sanitizer and GPU cases pass without removed inputs or changed
tolerances. There are **104 original Metal kernel cases** plus **140 packed-kernel
cases**. The new actual-model FP16/Q4 CPU/Metal/HF checks pass for both sizes,
including cached chunks and equal argmax IDs. Their maximum observed absolute
error is **0.000899910927**. An independent HF check also validates the evaluator's
negative log likelihood.

Kernel bounds are `1e-4 + 1e-5*abs(reference)`; model bounds are
`1e-3 + 1e-4*abs(reference)`. CPU reductions use F64, Metal uses F32 with fast math
and implicit FMA contraction disabled. Quantized inference is compared against HF
using the exact decoded weights. Quantization loss is a separate perplexity result.

| Model | Format / implementation | Prompt / output | Total tok/s | Decode tok/s | Peak RSS GiB | Peak footprint GiB |
|---|---|---:|---:|---:|---:|---:|
| Qwen 0.5B | f16 / engine | 47 / 64 | 82.784 | 90.444 | 0.973 | 0.999 |
| Qwen 0.5B | f16 / engine | 512 / 128 | 54.124 | 86.277 | 0.973 | 1.070 |
| Qwen 0.5B | q4_0 / engine | 47 / 64 | 81.262 | 89.261 | 0.313 | 0.340 |
| Qwen 0.5B | q4_0 / engine | 512 / 128 | 52.283 | 84.965 | 0.313 | 0.409 |
| Qwen 0.5B | q4_0 / llama.cpp | 47 / 64 | 233.543 | 258.993 | 0.446 | 0.147 |
| Qwen 0.5B | q4_0 / llama.cpp | 512 / 128 | 196.887 | 223.698 | 0.450 | 0.151 |
| Qwen 7B | f16 / engine | 47 / 64 | 5.933 | 6.592 | 9.229 | 14.298 |
| Qwen 7B | f16 / engine | 512 / 128 | 3.710 | 6.491 | 9.037 | 14.566 |
| Qwen 7B | q4_0 / engine | 47 / 64 | 6.272 | 7.126 | 4.045 | 4.093 |
| Qwen 7B | q4_0 / engine | 512 / 128 | 3.794 | 6.986 | 4.045 | 4.365 |
| Qwen 7B | q4_0 / llama.cpp | 47 / 64 | 25.851 | 27.449 | 4.352 | 0.322 |
| Qwen 7B | q4_0 / llama.cpp | 512 / 128 | 21.046 | 24.158 | 4.364 | 0.335 |

At 47/64, Q4 versus FP16 measured 81.262 versus 82.784
total tokens/s for 0.5B, and 6.272 versus 5.933 for 7B.
The speed effect differs by model; the table retains both results.

Conditions: Apple M5 MacBook Air, 24 GB, macOS 27.2, AC power and Low Power Mode
off at every observation. Medians of three requests; load and tokenization
excluded. Total throughput includes prefill and sampling. Decode covers the later
output tokens. Both engines use identical checked input token IDs and output
counts, GPU inference, F32 KV caches and one CPU thread. The long prompt is
canonically tokenized in this milestone; see [DESIGN](DESIGN.md).

Baseline: llama.cpp `1.0.0`, build `12359`, commit
`b1b770d90d94cad9e9ea5b993bdbc383a522fb28`. All tensor payloads in both FP16 and Q4
formats match byte for byte across the engines, including the per-tensor precision
policy. **No quantization mismatch was found.** The baseline GGUF also explicitly marks token 128247 (`</s>`) as CONTROL, matching
its pinned loader’s automatic reclassification; no weights, strings or merges
change, and every benchmark input ID is checked. See the saved token metadata
records and DESIGN.md. Runtime differences remain:
llama.cpp has optimized/fused kernels and auto flash attention, a different warmup,
and masks EOS to force length; this engine continues sampling through EOS. Its
decode timer includes selection while llama.cpp's decode timer excludes sampling.
Total timings include sampling in both. llama.cpp reserves a 2048-token context;
the engine grows its cache with the request. F32 activation/reduction settings
describe this engine; baseline internal arithmetic is not forced identical. Each baseline repeat uses a fresh process;
the engine loads once for three requests. See [metadata](bench/results/milestone4/metadata.json)
for exact commands and all differences. The engine is slower than llama.cpp in
these measured workloads.

Peak RSS and Mach physical footprint are separate process high-water marks, not
additive memory components. File-backed mappings affect them differently. Metal
allocation peaks are also saved. These figures do not measure total system use or
prove that compression/swapping never occurred. The large Q4 model's measured
peaks stay below the machine's physical memory.

| Model | FP16 perplexity | Q4_0 perplexity | Change |
|---|---:|---:|---:|
| Qwen2.5-0.5B | 21.4581 | 25.2335 | +17.59% |
| Qwen2.5-7B | 13.2542 | 13.5522 | +2.25% |

The fixed [WikiText-2 sample](bench/data/README.md) scores 2,040 targets in eight
independent 256-token windows, with no BOS and the full model vocabulary in the
softmax. The source revision, text checksum, exact token IDs and window policy are
pinned. These are small-sample regression scores, not full WikiText-2 or general
chat-quality results.

The 7B Q4 sustained run lasted **602.7 seconds**. Initial total throughput
was **6.196 tokens/s**, versus **6.270 tokens/s** in the final
interval. Rates aggregate complete requests intersecting the first/last minute;
actual endpoints, every request and power observations are saved. The denominator
is the sum of timed request durations, excluding inter-request bookkeeping. The soak follows
the other benchmarks without an idle cooldown, so initial does not mean cold. **No thermal
throttling is claimed:** no temperature or GPU-frequency telemetry was collected,
and a throughput change alone does not establish its cause.

![Quantization, quality and sustained throughput](bench/results/milestone4/quantization.png)

Evidence: [milestone 4 summary](bench/results/milestone4/summary.json),
[full test log](bench/results/milestone4/verification.txt),
[per-kernel timing table from milestone 3](bench/results/milestone3/summary.md),
[frame-capture integrity inventory](bench/results/milestone3/capture-integrity.json).
The capture bundle remains in the ignored repository cache; Xcode GUI inspection
is still pending. Historical results remain in [milestone 1](bench/results/milestone1),
[milestone 2](bench/results/milestone2), [milestone 3](bench/results/milestone3)
and the [earlier blocked GPU run](bench/results/milestone3-blocked-20261118).

GPT-2's full-suite oracle is HF eager F64 on unchanged F32 weights. Its original
short HF F32 checks pass. A historical supplementary repetitive long-input HF F32
check retains one violation; HF F32 itself differs from HF F64 there. That caveat
is preserved, not counted as an F32 pass.

## Limitations

- macOS/Apple Silicon only; GPT-2 is CPU-only. Only the pinned Qwen2 configurations
  are verified. No Qwen3, arbitrary architectures, scaled RoPE or sliding attention.
- Naive CPU kernels; no hand-tuned SIMD or thread pool, serving API, concurrent batching,
  speculative decoding, paged KV cache, int8 or MLX comparisons.
- Metal attention materializes score rows, with quadratic prefill scratch. No
  FlashAttention implementation or matrix-unit optimization. Packed weights decode
  to F32 arithmetic; there is no FP16 activation/compute path.
- No quantization calibration, importance matrix, variable group size or automatic
  precision selection. Q4 may reduce quality; the corpus sample is small.
- Text-only chat with system/user/assistant roles; no tools, images, general Jinja,
  repetition penalty or min-p. Tokens may split UTF-8 code points when streamed.
- Runtime files must remain unchanged while mapped. A model and its tokenizer must
  match. Copying the executable without its built metallib is unsupported.
- No production memory-pressure recovery or out-of-core inference. Long-context
  7B behavior beyond the measured workloads is unverified.
- Hosted CI, visual capture inspection and Ashwathram's review/exercises/quizzes
  remain pending. Performance evidence is from this machine and environment only.

## How this was built

Codex wrote the implementation, kernels, tests, tools, benchmarks and documentation.
Ashwathram directed the project and authorized build-first; his review is in
progress. No completed hands-on change, quiz or core implementation by Ashwathram
is claimed.

See [DESIGN](DESIGN.md) for decisions and rejected alternatives,
private LEARNING notes for deferred
exercises, private PROGRESS notes for verified/unverified status and planned hours,
and [BUILDLOG](BUILDLOG.md) for evidence-backed posts and demo recordings.

## References

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762), [GPT-2](https://github.com/openai/gpt-2).
- [Qwen2](https://arxiv.org/abs/2407.10671), [Qwen2.5](https://arxiv.org/abs/2412.15115).
- [RMSNorm](https://arxiv.org/abs/1910.07467), [RoPE](https://arxiv.org/abs/2104.09864),
  [GLU variants](https://arxiv.org/abs/2002.05202), [GQA](https://arxiv.org/abs/2305.13245).
- [safetensors format](https://github.com/huggingface/safetensors),
  [Hugging Face tokenizers](https://github.com/huggingface/tokenizers).
- [metal-cpp](https://developer.apple.com/metal/cpp/),
  [Metal Shading Language](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf).
- [Pinned llama.cpp baseline](https://github.com/ggml-org/llama.cpp/tree/b1b770d90d94cad9e9ea5b993bdbc383a522fb28),
  [WikiText](https://arxiv.org/abs/1609.07843).
