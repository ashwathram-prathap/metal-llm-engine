# llm-engine

A C++20 LLM inference engine from scratch, currently running GPT-2 on CPU, with a
direct Metal backend planned for Apple Silicon.

Milestone 1 implementation is ready for review. Later milestones have not started.
The engine contains no ML framework, BLAS, MLX, ggml, llama.cpp, or MPS routines.

## Build, test, and demo

Use macOS with Xcode command-line tools, CMake supporting workflow presets, curl,
and Ruby. The tested environment and exact dependency versions are recorded in
[the measurement metadata](bench/results/milestone1/metadata.json).

```sh
# One-command native release build and component tests; no weights needed.
cmake --workflow --preset build

# Reference setup uses Apple's Python by default; pinned supported versions
# are checked by the script. This environment is separate from the C++ engine.
bash tools/setup_reference.sh
bash tools/download_model.sh

# All core tests: components, actual-checkpoint HF comparisons, and sanitizers.
bash tools/test_all.sh

# Terminal output is the generated continuation; generation is greedy.
build/release/llm generate --model models/gpt2 \
  --prompt 'The capital of France is' --max-new-tokens 8

build/release/llm tokenize --model models/gpt2 --prompt 'Hello, world!'

# Rebuild, verify, benchmark, and generate a PNG chart plus raw evidence.
bash bench/run.sh
```

The recorded continuation is ` the capital of the French Republic, and`.
Downloads are revision-pinned, checksum-verified, and ignored by Git. The script
also retains the model card and upstream license beside the weights. Native build
dependencies are pinned by version and archive checksum; the reference environment
uses direct requirements plus a transitive constraints lock.

## What works

- Read-only memory-mapped safetensors with validated shapes and byte ranges,
  including unaligned payloads.
- Independently implemented GPT-2 byte alphabet, ranked BPE merge loop, and raw
  byte decoding; PCRE2 handles only Unicode pre-tokenization.
- Learned position embeddings, pre-LayerNorm causal attention, tanh GELU MLPs,
  residuals, and a tied output projection.
- Greedy terminal generation, EOS handling, explicit context checks, all-position
  logit export, and machine-readable benchmark output.
- Component tests, independent Hugging Face reference checks, sanitizer tests,
  and a macOS CPU GitHub Actions workflow. Hosted CI has not run from this session.

```mermaid
flowchart LR
    A[Prompt bytes] --> B[Unicode split and byte BPE]
    B --> C[Token IDs]
    W[Safetensors file] --> M[Validated mapped byte views]
    C --> F[GPT-2 CPU forward]
    M --> F
    F --> L[Logits]
    L --> G[Greedy selection]
    G --> D[Decode bytes to terminal]
    G --> C
    R[Hugging Face in tools only] -. correctness comparison .-> L
```

## Supported checkpoint

Only `openai-community/gpt2` at revision
`607a30d783dfa663caf39e06633721c8d4cfcd7e` is validated. It has 124,439,808 learned
parameters, with F32 weights and activations. Reductions use F64 accumulators;
this is not an all-F32 arithmetic benchmark. The pinned artifact also contains
unused attention-mask buffers. Its full weight-file size is recorded separately
from parameter count and resident memory in the metadata.

The pinned model card identifies the checkpoint as MIT licensed. Its upstream
MIT license permits this use with the license notice retained. The exact model
card, license source, hashes, and revision are in [the manifest](tools/gpt2-manifest.json).
This is a pretrained completion model, not an instruction/chat model.

## Correctness and CPU baseline

Measured on the Apple M5 MacBook Air with 24 GB memory, macOS 27.2, using a release
build on one engine thread. The workload has five prompt tokens and eight generated
tokens, one prompt-forward warmup, and three measured repetitions. Weights and
activations are F32, reductions F64, quantization absent, and KV caching absent.

| Implementation | Overall tokens/sec, median | First token, median | Subsequent tokens/sec, median | Peak process RSS |
| --- | ---: | ---: | ---: | ---: |
| This engine | 11.23 | 59.48 ms | 10.72 | 486.6 MiB |
| llama.cpp | Not measured | Not measured | Not measured | Not measured |

The llama.cpp comparison is scheduled for the later benchmark milestone; this
table makes no relative performance claim. First-token timing excludes loading
and tokenization. Subsequent steps still recompute the whole prefix. RSS includes
resident mapping pages and process allocations. These are short-run measurements,
not sustained or thermally characterized results.

All 56 tokenizer cases matched. Across six logit scenarios, all 5,628,784 logits
passed `abs(engine-reference) <= 0.001 + 0.0001*abs(reference)` against Hugging Face
eager CPU **F64**, loaded from the same unchanged F32 checkpoint. Maximum absolute
error was **0.000501421**. Argmax and both greedy continuations matched exactly.
The original short suite also passes against HF F32.

The added 64-token repetitive case has **one** supplementary HF F32 tolerance
violation, with maximum absolute difference **0.002826691**. On that case HF F32
itself differs from HF F64 by as much as **0.002750207**. The report retains this
discrepancy; the full-suite acceptance oracle uses higher precision, with the
original tolerance unchanged. We do not claim universal agreement with HF F32.

![Per-case numerical error relative to the fixed acceptance threshold](bench/results/milestone1/reference.png)

Raw evidence: [CPU samples](bench/results/milestone1/cpu.json),
[reference comparisons](bench/results/milestone1/reference.json),
[hardware, commands, precision, and source hashes](bench/results/milestone1/metadata.json).
`bench/run.sh` reproduces the measurements and chart into a new directory.

## Limitations

- No KV cache, Metal execution, lower-precision weights, quantization, sampling,
  batching, serving API, or multi-turn chat.
- No explicit SIMD, tiled matrix kernels, or thread pool; this is a naive
  correctness baseline. Repeated full-prefix computation scales poorly.
- Checkpoint context capacity is enforced without truncation or a sliding window.
  Long-context correctness is not exhaustively established by the tested inputs.
- Only the pinned GPT-2 checkpoint and tokenizer are validated. Inputs must be
  valid UTF-8; individual decoded token pieces may contain incomplete UTF-8 bytes.
- Weight files must remain unchanged while mapped. Loader checks do not defend
  against another process truncating a live mapping.
- Hosted CI, llama.cpp comparisons, and thermal behavior remain unverified.
- Ashwathram's implementation review, quiz, and hands-on extension are pending.

## How this was built

Codex wrote the implementation, tests, tooling, benchmark harness, and documentation.
Ashwathram directed the scope and approved the plan. His milestone code review and
documented hands-on change are still pending; this repository does not claim he
implemented the core algorithms. The contribution record lives in
[LEARNING.md](LEARNING.md), with the morning review at the top of [PROGRESS.md](PROGRESS.md).

## References

- [GPT-2 paper](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf): architecture and byte-level tokenization.
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762): scaled dot-product attention.
- [Layer Normalization](https://arxiv.org/abs/1607.06450) and [GELU](https://arxiv.org/abs/1606.08415).
- [Safetensors format](https://github.com/huggingface/safetensors#format) and [POSIX mmap](https://pubs.opengroup.org/onlinepubs/9799919799/functions/mmap.html).
- [PCRE2 Unicode patterns](https://www.pcre.org/current/doc/html/pcre2pattern.html).
- [Transformers GPT-2 reference](https://huggingface.co/docs/transformers/v4.53.3/model_doc/gpt2).
- [Pinned checkpoint card](https://huggingface.co/openai-community/gpt2/blob/607a30d783dfa663caf39e06633721c8d4cfcd7e/README.md) and [upstream MIT license](https://github.com/openai/gpt-2/blob/9b63575ef42771a015060c964af2c3da4cf7c8ab/LICENSE).

Design tradeoffs: [DESIGN.md](DESIGN.md). Build evidence and suggested demo:
[BUILDLOG.md](BUILDLOG.md).
