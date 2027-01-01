# llm-engine

An LLM inference engine in C++20. It runs GPT-2 on the CPU and Qwen2.5 on Apple Silicon, calling Metal directly, with no llama.cpp, MLX or PyTorch inside.

I'm using it to learn how loading, tokenization, attention, GPU kernels and quantization fit together. Codex wrote the code and tests under my direction, and Claude wrote five later fixes. I haven't finished reviewing it, and I didn't write the core code.

## How fast is it?

Qwen2.5-7B, 4-bit, on my M5 MacBook Air (24 GB, plugged in), 47 tokens in and 64 out:

| | Tokens per second while writing |
|---|---:|
| Before the Q4 kernel work | 7.1 |
| Now | 22.3 |
| llama.cpp, same machine | 27.2 |

The "before" figure comes from an earlier session. Long prompts are still the weak spot. [DETAILS.md](DETAILS.md) has every run, the matched battery-power numbers and how to reproduce them.

## How it fits together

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

## What it does not do

Only macOS on Apple Silicon, and only the pinned models. No serving API, batching or fused attention. The rest is in [DETAILS.md](DETAILS.md#limitations).

## More

[DESIGN](DESIGN.md) has the decisions and [BUILDLOG](BUILDLOG.md) the results. This public copy leaves out my study notes, so its commit IDs differ from my private one.

## Licence

The code is under the [MIT licence](LICENSE). The WikiText-2 sample in `bench/data/` keeps its own
[CC BY-SA 3.0 terms](bench/data/README.md).
