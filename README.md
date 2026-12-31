# llm-engine

My C++20 LLM inference project: GPT-2 on CPU and Qwen2.5 on Apple Silicon, using Metal directly and packed Q4_0 weights.

I use this project to learn how loading, tokenization, attention, GPU kernels and
quantization fit together. Codex wrote the implementation and tests under my
direction. Claude wrote five later fixes. My code review is in progress; hands-on changes and quizzes remain
pending.

The Q4 decode optimization changes how the GPU reads and unpacks weights. On my
M5 Air on AC power, the 7B 47/64 decode rate went from **7.126 to 22.333
tokens/s (3.13×)**; llama.cpp measured **27.181 tokens/s** in the same rerun.
The "before" number is from the earlier milestone 4 session, also on AC, so the
two halves were not measured back to back. A matched before/after pair on
battery is reported below.

## Build, test and run

I target Apple Silicon macOS with Xcode and its Metal compiler, CMake with workflow
presets, Ruby, ripgrep and Swift. Dependencies, reference packages and model files
are pinned. CoreFoundation supplies Unicode NFC; metal-cpp supplies the Metal API.
The engine has no PyTorch, BLAS, ggml, llama.cpp, MLX or MPS routines. Python/HF live
in the reference tooling; llama.cpp is only a benchmark baseline.

```sh
# Release build and native CPU tests, without model weights.
cmake --workflow --preset build

# Initial reference setup and pinned small models.
bash tools/setup_reference.sh
bash tools/download_model.sh
bash tools/download_model.sh models/qwen2.5-0.5b-instruct tools/qwen2-manifest.json

# Full regression suite, including HF, sanitizers, Metal and packed weights.
bash tools/test_all.sh

# Pinned 7B model and conversion through the same FP16 intermediate as the baseline.
bash tools/download_model.sh models/qwen2.5-7b-instruct tools/qwen7b-manifest.json
build/release/llm_quantize models/qwen2.5-7b-instruct \
  models/qwen2.5-7b-instruct-f16 f16
build/release/llm_quantize models/qwen2.5-7b-instruct-f16 \
  models/qwen2.5-7b-instruct-q4_0 q4_0

# Streaming chat; /reset clears the conversation and /exit quits.
build/release/llm chat --backend metal --model models/qwen2.5-7b-instruct-q4_0 \
  --temperature 0.7 --top-k 20 --top-p 0.8 --seed 42 --max-new-tokens 128

# Greedy demos.
build/release/llm chat --backend metal --model models/qwen2.5-7b-instruct-q4_0 \
  --prompt 'Explain the KV cache in two sentences.' --max-new-tokens 64
build/release/llm generate --model models/gpt2 \
  --prompt 'The capital of France is' --max-new-tokens 8
```

The converter refuses an existing destination; I skip conversion when its output
already exists. The reference setup downloads a checksum-pinned OpenSSL Python
into the ignored repository tooling directory. The optimization session used the
existing environment and installed nothing. Weights, caches and build products
stay out of Git.

CPU is the default backend. `--backend metal` applies to Qwen chat, generation,
logits and benchmarks; GPU errors do not silently fall back to CPU. For an
explicitly narrower CPU build/test I use `-DENGINE_METAL=OFF` and
`bash tools/test_all.sh --cpu-only`. The macOS GitHub Actions configuration builds
and tests CPU Release and sanitizer modes; it first passed on December 31, 2026.

## Architecture and features

```mermaid
flowchart LR
    P[Prompt or chat messages] --> T[Byte BPE and chat template]
    T --> I[Token IDs]
    W[Pinned safetensors shards] --> Q[C++ FP16 or Q4 converter]
    Q --> L[Validated packed safetensors]
    L --> C[CPU packed reference]
    L --> G[Shared Metal weights]
    I --> C
    I --> M[Qwen Metal kernels]
    G --> M
    K[Request-owned GPU KV cache] <--> M
    C --> S[Greedy or seeded sampling]
    M --> S
    S --> D[Streaming byte decoder]
    S --> I
    H[Independent Hugging Face oracle] -. logits .-> M
```

My current feature set covers:

- Memory-mapped safetensors with validated offsets/shapes, source-shard conversion,
  and a byte BPE tokenizer with Unicode normalization.
- GPT-2 LayerNorm, learned positions and GELU; Qwen RMSNorm, RoPE, SwiGLU and
  grouped-query attention. KV caches support chunking, reset and absolute positions.
- Temperature/top-k/top-p sampling, deterministic greedy generation, a Qwen chat
  template and terminal streaming. Literal control markers stay ordinary chat
  content; this does not prevent semantic prompt injection.
- Direct Metal projections, tiled prefill matmul, normalization, softmax, RoPE,
  attention and auxiliary kernels. Packed weights stay packed in shared memory;
  dequantization occurs in registers inside the kernels. Activations, reductions
  and KV cache are F32; the cache is GPU-private. Only logits return to the sampler.
- Group-32 Q4_0: a signed FP16 scale and 16 code bytes per block, or 4.5 bits per
  matrix weight including scales. Every matrix, including embeddings/output,
  uses Q4; norms and biases remain F32. There is no quantization calibration.

## Supported models

| Checkpoint | Pinned revision | License | Verified runtime |
|---|---|---|---|
| `openai-community/gpt2` | `607a30d783dfa663caf39e06633721c8d4cfcd7e` | MIT | CPU F32 |
| `Qwen/Qwen2.5-0.5B-Instruct` | `7ae557604adf67be50417f59c2c2f167def9a775` | Apache-2.0 | CPU/Metal F32, FP16, Q4_0 |
| `Qwen/Qwen2.5-7B-Instruct` | `a09a35458c702b33eeacc393d103063234e8bc28` | Apache-2.0 | Metal FP16/Q4_0; short CPU packed checks |

I pin tokenizer, configuration, license and weight checksums in the
[GPT-2](tools/gpt2-manifest.json), [0.5B](tools/qwen2-manifest.json) and
[7B](tools/qwen7b-manifest.json) manifests. The large checkpoint has 7,615,616,512
parameters. I call this a 7B result; I have not run a literal 8B checkpoint.

## Correctness

The final clean build and `bash tools/test_all.sh` pass with zero warnings.
The original inputs, tolerances and 140 packed-kernel cases are retained; 168 new
checks cover block/output tails, odd input offsets, bias, subnormal scales and
output guards. The original 104 Metal checks, CPU/HF suites and sanitizer checks
also pass. Both 7B FP16/Q4 reference suites pass, and greedy output IDs agree
across the before/after benchmark requests.

I compare implementation error on identical decoded weights, using kernel bounds
`1e-4 + 1e-5*abs(reference)` and model bounds `1e-3 + 1e-4*abs(reference)`.
CPU reductions use F64; Metal uses F32 with fast math and implicit FMA contraction
disabled. Quantization loss is evaluated separately. See the
[verification audit](bench/results/perf-q4/audit.json) and
[full test log](bench/results/perf-q4/verification/test-all.txt).

GPT-2's full-suite oracle is HF eager F64 on unchanged F32 weights. Its original
short HF F32 checks pass. I retain the historical supplementary long-input F32
mismatch in [BUILDLOG](BUILDLOG.md); I do not claim every prompt matches HF F32.

## Q4 decode measurements

#### AC power (20 November rerun)

| Model | Prompt/output | Before decode tok/s | After decode tok/s | Speedup | llama.cpp decode tok/s | After total tok/s |
|---|---:|---:|---:|---:|---:|---:|
| Qwen 0.5B | 47/64 | 89.261 | 222.207 | 2.489x | 269.923 | 175.962 |
| Qwen 0.5B | 512/128 | 84.965 | 183.503 | 2.160x | 219.143 | 76.657 |
| Qwen 7B | 47/64 | 7.126 | 22.333 | 3.134x | 27.181 | 15.406 |
| Qwen 7B | 512/128 | 6.986 | 21.330 | 3.053x | 23.055 | 6.090 |

Medians of three repetitions. "Before" is from
[milestone 4](bench/results/milestone4/benchmark-table.md); "after" and llama.cpp
are from the [raw AC rerun](bench/results/perf-q4-ac/after).
The optimized 7B 47/64 run peaked at 4.10 GiB physical footprint.

#### Battery power (matched before/after, 19 November)

| Model | Prompt/output | Before decode tok/s | After decode tok/s | Speedup | llama.cpp rerun decode tok/s | After total tok/s |
|---|---:|---:|---:|---:|---:|---:|
| Qwen 0.5B | 47/64 | 89.316 | 222.186 | 2.488x | 273.996 | 176.077 |
| Qwen 0.5B | 512/128 | 85.013 | 196.658 | 2.313x | 222.557 | 80.010 |
| Qwen 7B | 47/64 | 7.251 | 23.550 | 3.248x | 27.557 | 15.973 |
| Qwen 7B | 512/128 | 7.145 | 20.815 | 2.913x | 24.108 | 6.187 |

Conditions: Apple M5 MacBook Air, 24 GB, macOS 27.2, **Battery Power**, Low Power
Mode off at every recorded before/after observation. I use the milestone-4
measurement code, unchanged prompt IDs and output lengths, one prompt warmup and
three engine repetitions. Loading and tokenization are excluded. Decode counts
output tokens after the first; total throughput includes prefill and sampling.
All four before/after greedy sequences are identical. Raw samples, power
observations, source/binary hashes and exact commands are in
[before](bench/results/perf-q4/before/metadata.json) and
[after](bench/results/perf-q4/after/metadata.json).

The baseline is llama.cpp `1.0.0`, build `12359`, commit
`b1b770d90d94cad9e9ea5b993bdbc383a522fb28`, fully offloaded to Metal. Fresh audits
confirm byte-identical Q4 tensor payloads, matching group size, scale format and
per-tensor precision. Both use F32 K/V caches and checked identical prompt IDs.
The baseline GGUF normalizes token 128247's CONTROL classification to match its
loader; no tensor payload or prompt ID changes.

I retain the timing differences: engine decode includes greedy selection while
llama.cpp eval excludes it; both total timers include sampling. llama.cpp uses its
own graph warmup, masks EOS to force length, and reserves a 2048-token context.
My engine continues fixed-length greedy generation through EOS and grows its
cache. Baseline repetitions load a fresh process; the engine loads once for three
requests. Baseline internal arithmetic is not forced to match the engine's F32
policy. No thermal-throttling claim follows from these runs.

![Before and after Q4 decode measurements](bench/results/perf-q4/decode.png)

### Why it is slower than llama.cpp

The original Q4 kernel repeated scale conversion, byte loads and nibble arithmetic
for each weight. In the real 7B one-token diagnostic, projections took 136.738 ms
and achieved 29.085 GB/s of useful weight bandwidth, versus FP16's 148.784 ms and
95.041 GB/s. The block kernel reduces Q4 matvec time to 40.958 ms and raises that
rate to 97.101 GB/s by loading paired code bytes, unpacking four weights per lane,
sharing inputs across two rows and shortening accumulation chains. These are
payload rates, not DRAM-counter measurements. Profiling isolates dispatches and
changes scheduling; I measure throughput separately with profiling disabled.

On AC, the 7B decode gap at 47/64 is now 1.22× in llama.cpp's favor; at 512/128
it is 1.08×. I still see a larger total-throughput gap on the long prompt, where prefill
matters.
My engine still uses generic tiled FP32 prefill and separate attention operations;
llama.cpp has more tuned shapes, fused operations and auto flash attention. The
short-context profile identifies unpacking as the original dominant problem;
it does not quantitatively attribute the remaining gap to each difference. I
have not implemented matrix-unit prefill or fused attention in this change.

### Earlier quality, memory and sustained-run evidence

I keep [milestone 4's AC results](bench/results/milestone4/benchmark-table.md)
separate: its 7B 47/64 decode rates were 6.592 FP16, 7.126 Q4 and 27.449 llama.cpp
tokens/s. These are measurements of the earlier kernel.

| Model | FP16 perplexity | Q4_0 perplexity |
|---|---:|---:|
| Qwen2.5-0.5B | 21.4581 | 25.2335 |
| Qwen2.5-7B | 13.2542 | 13.5522 |

Those earlier quality scores use the pinned [WikiText-2 sample](bench/data/README.md),
2,040 targets in eight independent 256-token windows. They are small regression
scores, not a complete test-set or chat-quality evaluation. I have not repeated
the full corpus evaluation for this matvec change; packed logits and the short
HF-checked NLL metric pass.

The earlier Q4 run measured 4.093 GiB peak physical footprint at 47/64 and a
602.7-second soak with 6.196 initial versus 6.270 sustained total tokens/s. That
soak predates this optimization; I make no new sustained-speed claim. Peak RSS,
physical footprint and Metal allocations are distinct counters, not additive
components or proof that system compression/swapping never occurred.

## Reproduce the measurements

```sh
# Full milestone evidence, using fresh output directories and the pinned baseline.
bash bench/milestone4.sh

# Q4-only before/after workloads with the existing models/baseline. Default requires AC.
# Run 'before' on the original source and 'after' on the optimized source.
# Choose a fresh directory; existing measurement evidence is protected.
export PERF_Q4_RESULTS=bench/runs/perf-q4-rerun
bash bench/perf_q4.sh before
bash bench/perf_q4.sh after
# The 19 November matched pair used --battery for both phases.

# Full acceptance plus both 7B reference suites and byte audits; no setup installs.
bash bench/verify_perf_q4.sh
ruby bench/summarize_perf_q4.rb "$PERF_Q4_RESULTS"
ruby bench/audit_perf_q4.rb "$PERF_Q4_RESULTS"

# One real 7B decode step, with uninstrumented-logit agreement checks.
build/release/decode_profile models/qwen2.5-7b-instruct-q4_0 \
  bench/results/milestone4/short-ids.json bench/runs/decode-profile
ruby bench/summarize_decode_profile.rb bench/runs/decode-profile
```

The before source is recorded as `967c625` plus diagnostic instrumentation; its
performance kernels are unchanged. The phase names label measurements; they do
not switch source versions. Retain the benchmark tools when reproducing the
original source. [DESIGN](DESIGN.md) records the byte accounting,
profiling caveats, threadgroup experiment and the pinned public kernel studied
for ideas. The implementation was written independently.

## Limitations

- I support macOS/Apple Silicon and the pinned configurations only. GPT-2 is CPU-only;
  Qwen3, arbitrary architectures, scaled RoPE and sliding attention are unverified.
- CPU kernels are naive. There is no custom thread pool, NEON tuning, serving API,
  concurrent batching, paged cache, speculative decoding, int8 or MLX comparison.
- Attention materializes scores with quadratic prefill scratch. There is no fused
  FlashAttention or matrix-unit optimization; activation/compute precision is F32.
- Quantization has no calibration, importance matrix, automatic precision selection
  or adjustable group size. It can reduce model quality.
- Chat is text-only with system/user/assistant roles, without general Jinja, tools,
  images, min-p or repetition penalty. Streamed tokens can split UTF-8 code points.
- Runtime model files must remain unchanged while mapped. Direct sharded runtime
  loading, memory-pressure recovery and out-of-core inference are absent.
- Long-context 7B use beyond the measured workloads, a literal 8B checkpoint,
  and Xcode GUI capture inspection remain unverified. Hosted CI runs the CPU
  component tests only, not the Metal kernels or the model reference tests.
- The AC before/after figures come from two different sessions. My code review,
  exercises and quizzes remain pending; no core implementation is credited to me.

## How this was built

I planned the milestones, chose the models and benchmarks, directed the build with Codex (an AI coding agent), and ran the GPU validation and benchmark runs on my Mac. Codex wrote the implementation and tests. Claude wrote five fixes to model loading and tokenization on December 31, 2026, with their tests. I am now learning each component in depth, and as I rewrite components myself, this section will list them.

My review is in progress. No component rewrite or hands-on exercise is listed as
completed.

I track decisions in [DESIGN](DESIGN.md) and factual results in
[BUILDLOG](BUILDLOG.md). This public copy leaves out my personal study notes; its
history was rewritten to remove them, so commit IDs differ from my private original.

## References

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762), [GPT-2](https://github.com/openai/gpt-2).
- [Qwen2](https://arxiv.org/abs/2407.10671), [Qwen2.5](https://arxiv.org/abs/2412.15115).
- [RMSNorm](https://arxiv.org/abs/1910.07467), [RoPE](https://arxiv.org/abs/2104.09864),
  [GLU variants](https://arxiv.org/abs/2002.05202), [GQA](https://arxiv.org/abs/2305.13245).
- [safetensors](https://github.com/huggingface/safetensors), [Hugging Face tokenizers](https://github.com/huggingface/tokenizers).
- [metal-cpp](https://developer.apple.com/metal/cpp/), [Metal Shading Language](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf).
- [Studied llama.cpp Q4 Metal kernel at the pinned revision](https://github.com/ggml-org/llama.cpp/blob/b1b770d90d94cad9e9ea5b993bdbc383a522fb28/ggml/src/ggml-metal/kernels/mul_mv.metal),
  [WikiText](https://arxiv.org/abs/1609.07843).

## Licence

The code is under the [MIT licence](LICENSE). The WikiText-2 sample in `bench/data/` keeps its own
[CC BY-SA 3.0 terms](bench/data/README.md).
