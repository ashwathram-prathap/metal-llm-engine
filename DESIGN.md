# Design

## Scope and dependency boundary

The current engine implements GPT-2 and Qwen2.5 inference on one CPU thread,
plus direct Metal Qwen2.5 inference. C++20 owns file parsing,
tokenization, model arithmetic, and generation. nlohmann/json parses JSON; PCRE2
only performs Unicode pre-tokenization. Neither is an ML library. PyTorch and
Transformers are isolated in `tools/reference.py`; the engine never links them.
A fresh November 19 full acceptance run passes on the Apple M5, including the
large-position RoPE correction, all native Metal fixtures and Metal/CPU/HF
comparisons. Quantization remains subsequent work. The sections
through "Sources" record the milestone-1 design; the milestone-2 section below
supersedes its original cache, precision-format and architecture boundaries. The
milestone-3 section records the GPU implementation and its verification contract.

## Mapped weights and ownership

`SafeTensors` owns a read-only private POSIX mapping through an RAII object. Its
`TensorView`s borrow that mapping; they must not outlive the owner. Closing the
file descriptor after `mmap` is valid because the mapping retains the file.
The file must remain unchanged while mapped: another process truncating it can
still cause a fault. Mapping avoids an eager weight-sized allocation and copy,
but does not mean zero physical memory use: touching weights faults pages into RAM.

The loader checks header length, duplicate JSON keys, nonnegative dimensions,
shape multiplication overflow, byte counts, offsets, overlaps, holes, and trailing
data before exposing values. It supports little-endian F32 only. Scalars and
zero-length tensors are legal. Other dtypes fail explicitly.

The pinned GPT-2 artifact has an unaligned payload. `FloatView` stores bytes and
uses fixed-size `memcpy` loads, which are defined for unaligned addresses. Casting
those addresses to `float*` would assume alignment and C++ object lifetime rules
the file does not satisfy. Repacking the checkpoint or copying every weight into
an aligned array was rejected: the former changes the artifact, the latter loses
the loader's memory benefit. Computed activations are ordinary owned vectors.

## Tokenization

The GPT-2 regex splits valid UTF-8 into pieces without changing whitespace or
normalizing text. A reversible alphabet maps each input byte to a Unicode symbol.
For each piece, our BPE loop finds the adjacent pair with the lowest learned rank,
merges every non-overlapping occurrence of that pair, then repeats. Vocabulary
lookup happens after merging. Greedily taking the longest vocabulary word is a
different algorithm and was rejected. A hand-written ASCII splitter was rejected
because Unicode letters, numbers, and whitespace affect exact token IDs.

The literal `<|endoftext|>` is recognized before ordinary pre-tokenization.
`decode` returns raw bytes: a single token can contain only part of a UTF-8 code
point. Concatenated terminal writes preserve those bytes. Invalid input UTF-8 is
rejected, and normalization, generalized chat templates, and other tokenizers are
outside this milestone. Straightforward repeated scans make BPE quadratic in the
piece length; a heap-based implementation is unnecessary for this correctness base.

## Forward pass

Activations use contiguous row-major `[tokens, channels]` arrays. Token and learned
absolute position embeddings are added, followed by pre-normalized attention and
MLP residual blocks, final LayerNorm, and the tied embedding output projection.
GPT-2's misleadingly named `Conv1D` matrices are stored `[input, output]`; they are
dense projections, not spatial convolutions. Transposing them as if they were a
PyTorch Linear weight would silently change the model.

Attention slices Q, K, and V from a combined projection. Each head computes scaled
query/key dot products only for source positions at or before the current query,
then stable softmax and a weighted value sum. Omitted future entries are equivalent
to negative infinity before softmax. Masking probabilities after normalization
would change their sum and is incorrect. Only a row of attention scores is stored.
GPT-2 uses the tanh GELU approximation (`gelu_new`), not exact erf GELU. Dropout is
absent because this is inference. Tensor shapes and unsupported config variants
are checked when loading the model.

Weights and activations stay F32. Reductions use double accumulators to limit
cancellation and serial summation error, then round to F32 at operation boundaries.
This favors a reliable correctness baseline over speed. The numerical policy is
reported with the benchmark; it must not be described as all-F32 arithmetic.
The linear kernel streams weight rows with simple nested loops; it has no tiling,
explicit SIMD, BLAS, or custom threads. Compiler auto-vectorization is allowed.
`-ffp-contract=off` and no fast-math keep the baseline's arithmetic policy explicit.

## Generation and measurements

The final-position logits choose the lowest-ID maximum (deterministic greedy tie
breaking). Generation ends at EOS or the requested count. An empty prompt is
rejected; callers may explicitly supply the end-of-text token. Prompt plus requested
output must fit the context budget. This deliberately conservative check rejects
requests that would fit only if EOS happened early. No sliding window is implied.

Every generated token recomputes the whole prefix. KV caching is deferred to the
next milestone. `--all true` exports every logit row for correctness tests; normal
generation projects only the last row into the vocabulary. It still recomputes
the hidden states for all input tokens. Benchmarks ignore EOS for fixed workload
length and return JSON rather than terminal output.

First-token timing starts after model loading and tokenization. It includes the
forward pass and argmax. Subsequent step timing measures full-prefix recomputation,
not cached decode. Warmup is one prompt-only forward, not a whole generated sequence.
Peak RSS covers the process, including mapped resident pages, tokenizer, and scratch;
it is not weight-file size or a measurement of GPU memory. No thermal conclusion
can be drawn from the short CPU benchmark.

## Verification and extension boundaries

`tests/unit.cpp` constructs tiny independent fixtures for the loader, tokenizer,
math, and model. The reference tool verifies the exact asset hashes, token IDs,
all-position logits, causal prefix invariance, last-row export, greedy sequences,
EOS, context boundaries, and CLI rejection paths. The tolerance was fixed before
evaluation: `abs(actual-reference) <= 1e-3 + 1e-4*abs(reference)` for every tested
logit against Hugging Face eager CPU F64 using the unchanged F32 checkpoint;
argmax and generated IDs must also match exactly. The original five short F32
reference checks remain required. The added repetitive long case exposed rounding
in the F32 reference itself (verified against F64); that supplementary comparison
is retained in the report, including tolerance violations. We did not raise the
tolerance, drop the long input, or claim universal F32 agreement. Sanitizers check the native
component path. The full test command runs both groups.

General tensor graphs, a backend interface, polymorphic layers, and GPU buffer
abstractions were rejected for this milestone because there is only one architecture
and backend. Later implementations can retain this small CPU path as an oracle.
This is a tested checkpoint implementation, not a claim to support every GPT-2 fork.

## Sources

- [GPT-2 paper](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- [Safetensors format](https://github.com/huggingface/safetensors#format)
- [POSIX mmap](https://pubs.opengroup.org/onlinepubs/9799919799/functions/mmap.html)
- [PCRE2 pattern documentation](https://www.pcre.org/current/doc/html/pcre2pattern.html)
- [Transformers GPT-2 documentation](https://huggingface.co/docs/transformers/v4.53.3/model_doc/gpt2)

## Milestone 2: Qwen2.5 and request-owned caches

The CPU path now supports the pinned Qwen2.5-0.5B-Instruct checkpoint in addition
to GPT-2. `CpuModel` is a small command-line facade over two explicit architectures;
it does not introduce a graph executor or a general backend framework. Their math
and cache formats are shared where the semantics match. Metal and quantization
remain later work. All engine inference still uses one CPU thread and no ML library.

### BF16 and tensor layouts

BF16 file values expand exactly into owned F32 buffers by placing their bits in
the upper half of an IEEE F32 word. This preserves finite BF16 values, signed zero,
subnormals, infinities and NaN payload bits; it is not a numerical cast from a
16-bit integer. F32 tensors keep their original mapped byte views. Mixed-dtype
files are legal. An all-BF16 file is unmapped after conversion, while peak process
RSS still includes the period when the original mapping and expansions coexist.
Converted buffers and mapping views both borrow the `SafeTensors` owner's lifetime.

Qwen's linear weights use `[output,input]`, unlike GPT-2's `[input,output]` matrices.
A separate straightforward dot-product kernel preserves the file layout. Repacking,
BLAS, tiling and explicit SIMD were rejected for this correctness milestone.
Weights, activations and cache remain F32; sums use F64, then round at operation
boundaries. RoPE frequencies, angles, sine and cosine use F32 as in the HF reference.
The actual pinned config determines QKV biases, tied embeddings, GQA dimensions,
RMSNorm epsilon and RoPE base. Unsupported sliding windows, scaled RoPE and Qwen3
configs fail explicitly rather than silently producing a different model.

### Cache ownership, positions, and failure handling

A `KVCache` belongs to one model instance and one request. Each layer appends
position-encoded K and unmodified V in `[tokens,kv_heads,head_dim]` order. GQA maps
a query head to `query_head / (query_heads / kv_heads)`; it never duplicates cached
keys for each query head. This is both the attention semantics and the memory
saving. Logical cache bytes are `2 * layers * tokens * kv_heads * head_dim * 4`;
vector capacity and allocator overhead are excluded from that logical count.

A cached call takes **only new tokens**. Its position offset is the number already
cached. GPT-2 uses that offset for learned position embeddings; Qwen rotates new
queries and keys at the absolute offset before storing the keys. A query at chunk
row `t` sees exactly `offset+t+1` keys. This rule permits both prompt prefill and
multi-token suffix chunks without attending to future rows in the chunk.

Token IDs and the context budget are checked before mutation. Each layer appends
its own K/V, and the cache's committed length advances only after the forward
succeeds. An exception after mutation clears the cache so a half-written request
cannot be reused. A cache from another model instance is rejected. Model lifetime
must enclose cache use. `clear` retains vector capacity for reuse but resets the
logical content. Recomputing a full prefix uses a fresh cache and the same math,
which avoids a divergent second implementation of attention; chunk and generation
tests still establish that reuse produces identical results.

### Tokenization and the chat trust boundary

Qwen's pinned tokenizer specifies NFC normalization and a different Unicode regex
(single-digit splitting, case-insensitive contractions and different newlines).
CoreFoundation supplies Unicode NFC; PCRE2 only splits; our byte alphabet and
ranked BPE still perform the actual encoding. Qwen's merge file has no version
header. Added-token metadata is parsed separately from the base vocabulary.
No Jinja or upstream tokenizer execution occurs in the engine.

The supported template is Qwen's text-only system/user/assistant conversation,
including its default system message and assistant generation prefix. Tool calls
and multimodal template branches are not implemented. The model pads its output
matrix beyond the named tokenizer vocabulary; full-logit tests include every row,
but generation excludes unnamed padded rows from sampling.

`qwen_chat_prompt` inserts structural control IDs explicitly. It tokenizes the role
name, newline and message content together with **all added-token recognition
disabled**. Combining the newline with content matters for exact BPE at leading
newlines. Typed `<|im_start|>`, `<|im_end|>`, `<|endoftext|>` and tool markers become
ordinary byte-BPE text. Both the configured system message and user content follow
this rule. Raw `tokenize`/`generate` are explicit lower-level tools and can recognize
markers; `chat` cannot accept raw ID files. This prevents token-level boundary
forgery, not semantic prompt injection or a model deciding to follow text it reads.

Multi-turn chat retains exact token IDs, including generated tokens, and reuses
the cache across turns. It does not decode and re-tokenize old model output, which
could alter boundaries. The last sampled token has not entered the cache yet, so
an EOS can be replaced by the canonical message-end marker before the next call.
A response truncated at the output cap is explicitly closed. `/reset` clears the
history and cache; EOF or `/exit` exits. Context overflow is rejected without
silent truncation. Bytes are flushed after each selected non-EOS token; individual
pieces can split a UTF-8 character, so concatenated output is the meaningful text.

### Sampling and measurement contracts

Temperature zero is greedy with the lowest-ID tie break. Otherwise apply temperature,
keep top-k (zero means unrestricted), keep the smallest descending probability
prefix reaching top-p, include its crossing token, then renormalize. Sorting ties
uses token ID. Invalid/nonfinite arguments and logits fail explicitly. The sampler
uses `mt19937_64` and an explicit high-53-bit mapping to `[0,1)`; it avoids the
implementation-dependent mapping of `discrete_distribution`. Reproducibility means
identical IDs for the same seed, logits, policy and numerical environment, not
agreement with Hugging Face's different RNG. A chat session keeps its RNG state
across turns, including `/reset`; resetting history does not reseed the sampler.

`generate` and `chat` default to greedy cached inference. Nonzero sampling options
are explicit and do not silently inherit `generation_config.json`'s repetition
penalty. No repetition penalty is implemented. `bench` forces greedy fixed-length
output and rejects sampling flags so EOS cannot shorten a measurement. Each
benchmark mode has its own process; warmup is one prompt forward, with a fresh
cache for each measured sample. First-token time includes prefill and token
selection, excludes loading/tokenization, and is distinct from subsequent-token
throughput. RSS is a process high-water mark, not steady-state weight memory.

### Reference and completion boundaries

`tools/qwen_reference.py` fixes the Qwen oracle to HF eager CPU F32 with exactly
expanded BF16 weights. Every logit uses the predeclared bound
`abs(actual-reference) <= 0.001 + 0.0001*abs(reference)`. No tolerance changes or
input exclusions are permitted. It retains a failure record before stopping.
Tests include ordinary and plain-text tokenization, template parity, actual chat
marker injection, all-position logits including a long prompt, chunked cache
bitwise comparisons, cached/uncached/HF greedy IDs, fixed seeds, multi-turn reset,
and early streamed bytes. Native fixtures additionally cover numerical primitives,
GQA head grouping, context boundaries, cache identity and malformed arguments.
ASan/UBSan run native fixtures and real-checkpoint chat/generation smoke tests.
The existing GPT-2 oracle and its documented F32/F64 caveat remain unchanged.

The milestone-2 planning preflight inspects Qwen3-8B metadata only. It requires Q/K
RMSNorm, bias-free attention projections, untied output weights, checkpoint shards,
and a different chat template before it can be supported. See the pinned metadata
inspection in `bench/results/milestone2/next-model-inspection.json`. No 8B inference,
quantization, Metal implementation or Qwen3 correctness claim belongs to milestone 2.

## Milestone 3: direct Metal Qwen implementation

The first external GPU run exposed a large-position RoPE discrepancy. The shared
coefficient correction below now passes the full November 19 acceptance run:
native kernels, Metal/CPU/HF logits, chunked caches and exact greedy sequences.
CPU remains the default for explicit backend selection. No numerical bound has
been relaxed and no CPU reference input was removed. Results are retained under
`bench/results/milestone3/`; the earlier blocked run is archived separately under
`bench/results/milestone3-blocked-20261118/`.

### Explicit architecture and backend selection

`Model` replaces the CLI-only `CpuModel` facade. It owns exactly one GPT-2 CPU,
Qwen2 CPU or Qwen2 Metal implementation. `--backend metal` rejects GPT-2 and fails
on unavailable devices; a CPU fallback would mislabel both tests and benchmarks.
The Qwen configuration parser and tensor-shape validation are shared by CPU and
GPU. Their tensor arithmetic remains separate; RoPE coefficient generation is
now shared explicitly to remove backend-specific phase differences. HF remains
an external model oracle. A generic graph executor was rejected:
there are still only two architectures and one GPU architecture implementation.

The macOS-only build uses pinned Apple metal-cpp headers and the Metal/Foundation
frameworks directly. It calls no MPS, BLAS or ML framework. The shader compiler
produces AIR and links the metallib; both stages use the `metal` driver, which also
works with the installed toolchain that does not expose `xcrun metallib`. Module
caches and dependencies stay in the checkout. CPU CI and sanitizers explicitly
disable the GPU build. The full local acceptance command always attempts GPU
validation and treats an unavailable device as a failure, never a skip.

### Ownership and unified memory

`SafeTensors` accepts an optional allocation callback returning both a writable
F32 span and an owning object. The Metal backend supplies shared `MTL::Buffer`
allocations. BF16 bits expand directly into those buffers, and F32 fixtures copy
once from the validated byte mapping. No intermediate CPU F32 model or second
persistent weight copy is created. The mapping is released after loading when no
view borrows it. CPU loading behavior remains unchanged. Native sanitizer tests
cover the allocation callback, lifetime, exact BF16 bits and malformed allocation.

Weights and activations use shared storage on an Apple unified-memory device.
CPU/GPU visibility does not grant permission to race: CPU writes token IDs and
the RoPE table before submission and reads final logits only after command-buffer completion. Sampling
and terminal streaming remain on CPU. Only selected logits are copied into the
existing vector-returning API; no per-layer activation or KV state is copied to
CPU. All-position exports intentionally read every logit for reference tests.

Each request owns GPU-private key/value buffers, with compact KV-head layout.
Capacity starts at at least 128 positions, doubles on demand, and is capped by the
model context limit. Growth blits only the committed prefix between GPU buffers;
it never downloads the cache. Reset changes logical length while retaining
capacity. The next append overwrites reused positions, and causal attention never
reads the stale suffix. An exception clears logical state and discards device
state, including allocations whose growth blits were encoded but never submitted.
Model identity and token/context validation happen before mutation. Caches are
move-only so a copied handle cannot accidentally alias another request's GPU state.

### Kernels and submission

Single-row projections use one SIMD group per output, with four outputs per
threadgroup. Prefill uses a 16-by-16 tiled matrix multiply in threadgroup memory;
partial rows, columns and reduction tiles load zero and still reach every barrier.
The output-projection input offset selects the final row without a gather/copy.
RMSNorm fuses square reduction, inverse-root normalization and learned scaling.
Softmax subtracts a row maximum, exponentiates and reduces before division. All
threads participate in its barriers, including rows shorter than a threadgroup.

RoPE rotates matching channels in the two halves at absolute cache positions,
using the CPU-generated coefficients described below.
Attention comprises QK score computation, causal masking before softmax, and a
probability/value reduction. Query heads map to KV heads without duplicating K/V.
This materializes `[new_tokens, query_heads, total_tokens]` scratch; it is simpler
to inspect than a streaming fused attention kernel but has quadratic prefill
memory growth. FlashAttention is outside this milestone. SwiGLU and residual add
operate in place where each thread owns its element. Embedding gather and KV
append also run on the GPU.

A forward records all layers and vocabulary projection in one command buffer,
using a serial compute encoder and tracked resources. A cache-growth blit precedes
compute. The runtime retains command-buffer resources and waits once at the
sampling/API boundary; waiting after each kernel was rejected because it would
add repeated submission and CPU/GPU synchronization costs. Scratch buffers belong
to the request and are reused across layers and decode calls.

The kernel ABI uses a shared scalar-only parameter header and checks flattened
indices fit uint32. Pipelines require the Apple 32-lane SIMD width and support
for 256-thread groups. No implicit FMA contraction or fast-math is enabled. Metal
reductions are F32 because Apple GPU shader arithmetic does not provide the CPU
oracle's F64 policy. Native kernel bounds are `1e-4 + 1e-5*abs(CPU)`; model bounds
remain `1e-3 + 1e-4*abs(reference)`. The first external run met the model bounds
but failed one kernel case; the corrected implementation passes every required
case. Plausible text or shader compilation cannot replace those checks.

### Large-position RoPE: shared CPU coefficients (November 19 correction)

The original shader independently evaluated `pow`, `sin` and `cos` with Metal's
F32 math functions, while CPU RoPE used the C++ float overloads. Identical formulas
and disabled fast-math do not make different math libraries return identical
bits. For pair index `d`, the original CPU sequence is:

```text
frequency = 1.0F / pow(theta, float(2*d) / float(head_dim))
angle     = float(offset + row) * frequency
cosine    = cos(angle)
sine      = sin(angle)
```

Large positions amplify small frequency errors into phase errors; trigonometric
argument reduction can differ even for identical large F32 angles. The observed
`rope-offset-32767` failure had 70 violations among 2,688 values and maximum
absolute error `0.0005545616149902344` against `1e-4 + 1e-5*abs(CPU)`. The log
identifies the RoPE discrepancy, but does not isolate how much came from `pow`,
angle rounding or trigonometric argument reduction. The defect was allowing the
two backends to generate their rotation coefficients independently under these
strict agreement bounds; the fix removes all those sources of phase divergence.

`src/qwen_math.cpp` now has one `rope_rotation` helper with that unchanged F32
operation order. CPU `math::rope` calls it directly, without a new allocation.
`math::rope_table` calls the same helper to fill `[new_tokens, head_dim]` floats:
each row stores `head_dim/2` cosines followed by `head_dim/2` sines. Its row zero
represents the absolute cache offset, not position zero. Shape, theta and absolute
position overflow are validated on the host.

The request owns a shared `MTL::Buffer` for this table, with scratch capacity
reused across calls. Each forward fills only its active rows directly in shared
memory before submission. Q and K, despite different head counts, use the same
coefficients in every layer. The table remains immutable until `batch.finish()`;
the next call can then refill it, including after cache reset or a shorter decode
step. The shader receives `x` at buffer 0, the table at buffer 1 and shape
parameters at buffer 2. It performs only `a*c-b*s` and `b*c+a*s`, preserving the
original split-half pairing and disabled FMA contraction. No activation readback,
temporary upload copy or per-layer CPU/GPU fence is added.

The cost is host coefficient preparation plus `new_tokens * head_dim * sizeof(float)`
active shared storage; retained capacity follows the largest chunk in the request.
This avoids regenerating coefficients per head/layer or storing a full context
table for every request. Replacing the CPU formula with F64 angles or reducing
angles modulo a host constant was rejected because it changes the existing CPU
rounding policy; relying on a different GPU trig variant still leaves independent
frequency computation. Looser bounds and dropping the failing case were rejected.
No speed improvement is claimed before measurement.

CPU regression tests compare tables exactly with CPU basis rotations at offsets
0, 7, 511 and 32767, check chunk equivalence and decode reuse, and reject malformed
tables/positions. The original GPU case retains its name, inputs, shape and bounds;
additional cases reuse its table for KV heads. Full model/HF checks retain their
inputs and tolerances. Shared coefficient tests establish agreement, while the
HF suite checks the model semantics independently. GPU validation now passes on
the M5 with both large-offset Q/K rotations matching the CPU exactly. Compilation
and CPU tests alone would not have established this.

References: [RoPE](https://arxiv.org/abs/2104.09864),
[Metal Shading Language math functions and accuracy](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf),
[shared resource storage](https://developer.apple.com/documentation/metal/setting-resource-storage-modes).

### Measurement and profiling contract

The first overnight run passed numerical checks, both benchmarks and capture,
but its full-log warning audit found urllib3 2 running on Apple's LibreSSL Python.
The reference setup now defaults to a checksum-pinned standalone CPython with
OpenSSL, downloaded into `tools/.bootstrap/` from the upstream GitHub release.
The existing ML package pins are retained; the additional setuptools dependency
is pinned as well. The full suite checks TLS compatibility before running, and
the benchmark metadata records Python, SSL and installed package versions.
Using an older urllib3 or suppressing its warning was rejected: correcting the
runtime meets the library's declared requirements while retaining its version.
The runtime remains separate from the C++ engine and all reference caches and
temporary files remain inside the repository. See
[python-build-standalone](https://github.com/astral-sh/python-build-standalone).

`bench/milestone3.sh` clean-builds, checks warnings, runs the full acceptance
command and records explicit failure status. CPU completion must be observed
before it proceeds to any CPU-only measurements after a GPU block. It captures
`pmset` at preflight and before/after each workload. The Qwen CPU/Metal workloads
share exact prompt IDs (47/64 and 512/128); all repetitions and both backends must
produce identical greedy IDs. GPT-2's uncached 5/8 recheck uses the unchanged
checkpoint and prompt. No claim about a historical speed difference follows from
power observations alone, since historical power was not recorded.

`metal_bench` measures isolated warmed kernels at those prefill shapes and at the
first decode position. Each GPU timestamp spans a command buffer repeating one
operation, then divides by dispatch count. Host submit/wait timings are recorded
separately. These are microbenchmarks with synthetic F32 buffers, not a sum of
per-dispatch timings inside real inference. In-place kernels operate repeatedly
on their prior outputs; input-dependent performance is not characterized.
The RoPE microbenchmark fills its CPU coefficient table before timing, and records
that exclusion in its JSON. End-to-end model latency includes table preparation.

A programmatic Metal frame capture records a real prompt forward only after GPU
correctness passes. The trace path and command status are recorded. Run
`ruby bench/inspect_metal_capture.rb RESULTS_DIR` to check the bundle's files,
property lists and SHA-256 inventory, then regenerate the summary with
`ruby bench/summarize_milestone3.rb RESULTS_DIR`. Artifact inspection and kernel
timestamps satisfy this session's machine profiling evidence; neither is an
Xcode GUI review. That inspection, like Ashwathram's code review, remains pending
and is reported separately. Large trace artifacts stay in the ignored cache.
No thermal conclusion follows from these short benchmarks.
