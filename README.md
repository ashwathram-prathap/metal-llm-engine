# llm-engine

A macOS-only C++20 LLM inference engine from scratch, with verified GPT-2 CPU
inference and Qwen2.5 inference on CPU and a direct Metal GPU backend.

**Milestone 3 machine verification passes.** The full CPU/Metal/reference suite,
CPU-versus-Metal benchmarks, kernel timings and a programmatic frame capture are
recorded in [the evidence summary](bench/results/milestone3/summary.md).
Codex wrote the implementation and tests. Ashwathram's review is in progress;
hands-on changes and quizzes remain deferred.

The engine contains no ML framework, BLAS, ggml, llama.cpp, MLX or MPS routines.
Metal uses Apple's metal-cpp directly; PyTorch and Transformers are reference tools
only. CPU remains the default and backend selection is explicit.

## Build, test and demo

Requirements: macOS on Apple Silicon, Xcode with its Metal shader compiler, CMake
with workflow presets, ripgrep, curl, Ruby and Swift for charts. CoreFoundation handles
Unicode NFC. Models, dependency versions and reference wheels are pinned.
Weights, build products, Python environments and caches stay outside Git.
The default reference Python is a checksum-pinned OpenSSL build downloaded into
`tools/.bootstrap/`; it avoids the urllib3/LibreSSL incompatibility in Apple’s
bundled Python. `REFERENCE_PYTHON` can select another compatible OpenSSL runtime.

```sh
# One-command Release build and native CPU component tests, no weights needed.
cmake --workflow --preset build

# Pinned reference environment and checksum-verified checkpoints.
bash tools/setup_reference.sh
bash tools/download_model.sh
bash tools/download_model.sh models/qwen2.5-0.5b-instruct tools/qwen2-manifest.json

# Full acceptance: CPU, HF, sanitizers, Metal kernels and Metal/CPU/HF logits.
bash tools/test_all.sh
# A narrower diagnostic, not full GPU acceptance:
bash tools/test_all.sh --cpu-only

# Streaming GPU chat; /reset clears history and /exit quits.
build/release/llm chat --backend metal --model models/qwen2.5-0.5b-instruct \
  --temperature 0.7 --top-k 20 --top-p 0.8 --seed 42 --max-new-tokens 128

# Greedy single turn; CPU uses the same command with --backend cpu.
build/release/llm chat --backend metal --model models/qwen2.5-0.5b-instruct \
  --prompt 'Explain a KV cache in two sentences.' --max-new-tokens 64

build/release/llm generate --model models/gpt2 \
  --prompt 'The capital of France is' --max-new-tokens 8

# Clean build, full acceptance, both CPU/Metal workloads, kernel table and capture.
bash bench/milestone3.sh
# Afterward, use the directory printed by the driver:
ruby bench/inspect_metal_capture.rb bench/results/milestone3
ruby bench/summarize_milestone3.rb bench/results/milestone3
ruby bench/audit_milestone3.rb bench/results/milestone3
```

The last three commands above inspect the selected saved run. For a newly generated
run, substitute its `bench/runs/` directory. The ignored capture bundle must still
be present to regenerate its integrity inventory. The committed inventory preserves
its hashes without committing the large trace.

`--backend cpu|metal` applies to generation, chat, logits and benchmarks. Metal
supports Qwen2; GPT-2 and unavailable-device requests fail explicitly without CPU
fallback. To build CPU-only, configure with `cmake --preset release -DENGINE_METAL=OFF`.
Hosted macOS CI and the sanitizer preset disable Metal; hosted CI execution has
not been verified in this session. The normal build requires `xcrun metal`.

Greedy is the default. A positive temperature enables sampling; top-k zero and
top-p one disable their respective filters. `--json true` exposes IDs and timing.
`logits --all true --output FILE` exports F32 rows; `--chunk-size N` exercises cache
chunking. `bench` ignores EOS to preserve the requested output length.

## Architecture and features

```mermaid
flowchart LR
    U[Chat messages] --> T[Qwen template and byte BPE]
    P[Raw prompt] --> B[Model-specific byte BPE]
    T --> I[Token IDs]
    B --> I
    W[Safetensors] --> L[Mapped F32 or BF16 expansion]
    I --> C[GPT-2 or Qwen CPU forward]
    I --> M[Qwen Metal forward]
    L --> C
    L --> M
    K[CPU request KV cache] <--> C
    G[GPU request KV cache] <--> M
    C --> S[Greedy or seeded sampling]
    M --> S
    S --> D[Streaming byte decoder]
    S --> I
    R[HF reference tools] -. logits and tokenizer checks .-> C
    R -. logits checks .-> M
```

- Memory-mapped safetensors, exact BF16 expansion and an independent byte BPE tokenizer.
- GPT-2 LayerNorm, learned positions, causal attention and GELU on CPU.
- Qwen RMSNorm, RoPE, SwiGLU, grouped-query attention and output projection.
- Request-owned KV caches, absolute-position chunking, seeded temperature/top-k/top-p,
  streaming chat, context bounds, reset and both Qwen EOS IDs.
- Metal matvec, tiled matmul, fused RMSNorm, softmax, RoPE, attention, SwiGLU,
  residual add, embedding and KV append. Weights expand directly into shared
  buffers; private KV buffers grow through GPU blits. No per-layer CPU readback.
- Component tests, full-logit HF references, GPU fixtures and CPU ASan/UBSan.

Chat message text uses ordinary encoding: literal control-marker spellings cannot
insert structural token IDs. This protects template boundaries, not against
semantic prompt injection. Raw tokenization and generation remain lower-level APIs.

## Supported models

| Checkpoint | Immutable revision | License | Runtime |
| --- | --- | --- | --- |
| `openai-community/gpt2` | `607a30d783dfa663caf39e06633721c8d4cfcd7e` | MIT | CPU, F32 weights/cache, F64 reductions |
| `Qwen/Qwen2.5-0.5B-Instruct` | `7ae557604adf67be50417f59c2c2f167def9a775` | Apache-2.0 | CPU or Metal; BF16 checkpoint expands exactly to F32 |

Both are ungated. The [GPT-2 manifest](tools/gpt2-manifest.json) and
[Qwen manifest](tools/qwen2-manifest.json) pin every artifact and license checksum.
Metal uses F32 reductions; CPU uses F64 reductions. Qwen3 metadata inspection is
historical planning evidence, not supported-model status.

## Verified results

The clean build and full acceptance log contain **zero warnings**. All **331 native CPU checks**,
both HF suites, sanitizers and real-checkpoint smoke tests pass. GPU acceptance
passes **104 native comparison cases** and **519469184 logit comparisons**
across **35 full/chunked/last-row checks**, with zero violations and zero argmax
mismatches. These totals include repeated comparisons against CPU and HF, not
that many distinct logits. Maximum absolute model error is **0.000622272491455**.
All **3 greedy continuations** agree across CPU, cached/uncached Metal and HF.

Every native kernel comparison uses `1e-4 + 1e-5*abs(CPU)`. Model comparisons use
`1e-3 + 1e-4*abs(reference)` against both CPU and HF. All original inputs and bounds
are retained, including the large-offset RoPE case and the additional long Metal
input. The shared RoPE table fixes differing host/GPU phase calculations while
preserving the CPU operation order.

| Model/backend | Prompt/output | Overall tokens/s | First token (ms) | Decode tokens/s |
| --- | ---: | ---: | ---: | ---: |
| gpt2-short-uncached-cpu | 5/8 | 11.2819 | 59.24 | 10.7716 |
| qwen-short-cpu | 47/64 | 2.9093 | 7776.00 | 4.4281 |
| qwen-short-metal | 47/64 | 53.2908 | 68.05 | 55.6076 |
| qwen-long-cpu | 512/128 | 1.1055 | 85845.94 | 4.2494 |
| qwen-long-metal | 512/128 | 40.7439 | 781.21 | 53.8012 |

Conditions: Apple M5 MacBook Air, 24 GB, macOS 27.2; AC power and Low Power Mode
off in every recorded observation. One CPU engine thread; F32 weights, activations
and KV cache, no quantization. Medians of three repeats after one prompt warmup;
loading and tokenization excluded. First-token time includes prefill and selection;
decode throughput covers later tokens. CPU and Metal greedy IDs match for every
measured workload and repetition. Peak RSS is a process high-water mark, not a
claim about steady-state weight memory or total system memory.

![CPU and Metal throughput](bench/results/milestone3/cpu-metal.png)

The [per-kernel table](bench/results/milestone3/summary.md) records isolated warmed
GPU command-buffer timestamps. Synthetic buffers and repeated in-place operations
make these microbenchmarks distinct from timings inside real inference. RoPE table
preparation is excluded there and included in end-to-end measurements. A real
prefill capture and its [integrity inventory](bench/results/milestone3/capture-integrity.json)
are retained; an Xcode GUI inspection has not been performed. No thermal claim is
made from these short measurements.

| Competing engine | Status |
| --- | --- |
| llama.cpp | Not measured yet; milestone 4 requires a matched checkpoint/quantization comparison |

Historical evidence remains in [milestone 1](bench/results/milestone1),
[milestone 2](bench/results/milestone2) and the
[earlier blocked Metal run](bench/results/milestone3-blocked-20261118).
GPT-2's full-suite oracle is HF eager F64 on unchanged F32 weights. The original
short HF F32 checks also pass. Its supplementary repetitive long-input HF F32
check retains one violation; HF F32 itself differs from HF F64 on that input.
That caveat remains in the reference reports and is not counted as an F32 pass.

## Limitations

- GPT-2 is CPU-only. No quantization, FP16 compute, large-model run, serving API,
  concurrent batching, CPU SIMD/thread pool or speculative decoding yet.
- Metal attention materializes score rows with quadratic prefill scratch. It is
  not FlashAttention. Cache memory grows with context, and naive CPU prefill is slow.
- Only pinned checkpoints and configurations are verified. Sharded weights,
  Qwen3, sliding-window/scaled-RoPE variants and arbitrary architectures are unsupported.
- Text-only Qwen chat supports system/user/assistant roles, not tools, images or a
  general Jinja interpreter. No repetition penalty or min-p sampling.
- F32 mapped backing files must remain unchanged; external truncation can fault.
  BF16 expansion increases memory. Copying the binary without its build metallib
  is not a supported installation method.
- Streaming tokens can split UTF-8 code points. Seed reproducibility is tested
  within the pinned environment, not across arbitrary backends or HF's RNG.
- Xcode GUI capture review, hosted CI execution, llama.cpp comparison, sustained
  performance, human review, hands-on changes and quizzes remain pending.

## How this was built

Codex wrote the code and tests, plus tools, benchmarks and documentation.
Ashwathram directed the work and authorized build-first; his review is in progress.
No completed hands-on change, quiz or core algorithm implementation by Ashwathram
is claimed. Nothing has been pushed or merged by Codex in this session.
See [PROGRESS.md](PROGRESS.md), [DESIGN.md](DESIGN.md), [LEARNING.md](LEARNING.md)
and [BUILDLOG.md](BUILDLOG.md).

## References

- [metal-cpp](https://developer.apple.com/metal/cpp/), [Metal resource storage](https://developer.apple.com/documentation/metal/setting-resource-storage-modes), [GPU capture](https://developer.apple.com/documentation/metal/capturing-a-metal-workload-programmatically), [Metal Shading Language](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf).
- [GPT-2](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf), [Attention Is All You Need](https://arxiv.org/abs/1706.03762), [LayerNorm](https://arxiv.org/abs/1607.06450), [GELU](https://arxiv.org/abs/1606.08415).
- [Qwen2](https://arxiv.org/abs/2407.10671), [Qwen2.5](https://arxiv.org/abs/2412.15115), [RMSNorm](https://arxiv.org/abs/1910.07467), [RoPE](https://arxiv.org/abs/2104.09864), [GLU variants](https://arxiv.org/abs/2002.05202), [GQA](https://arxiv.org/abs/2305.13245).
- [Nucleus sampling](https://arxiv.org/abs/1904.09751), [HF cache](https://huggingface.co/docs/transformers/v4.53.3/cache_explanation), [chat templates](https://huggingface.co/docs/transformers/v4.53.3/chat_templating).
- [Safetensors](https://github.com/huggingface/safetensors#format), [POSIX mmap](https://pubs.opengroup.org/onlinepubs/9799919799/functions/mmap.html), [PCRE2](https://www.pcre.org/current/doc/html/pcre2pattern.html), [Unicode normalization](https://www.unicode.org/reports/tr15/).
- [Pinned GPT-2 card](https://huggingface.co/openai-community/gpt2/blob/607a30d783dfa663caf39e06633721c8d4cfcd7e/README.md), [MIT license](https://github.com/openai/gpt-2/blob/9b63575ef42771a015060c964af2c3da4cf7c8ab/LICENSE), [pinned Qwen card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/README.md), [Apache-2.0 license](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/LICENSE).
