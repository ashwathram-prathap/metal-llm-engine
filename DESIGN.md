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

## Milestone 4: packed weights and a reproducible large-model comparison

### Storage and arithmetic

`Q4_0` stores a row in groups of 32 weights. Each group contains one signed IEEE
binary16 scale followed by 16 bytes of codes. The low nibbles encode positions
0–15 and the high nibbles positions 16–31. Reconstruction is
`weight = (code - 8) * scale`. The scale uses the first largest-magnitude signed
weight divided by -8; codes use the unrounded F32 scale, and the stored scale
rounds to binary16, ties to even. A partial row group pads unused codes with 8.
The 18-byte group costs 4.5 bits per matrix weight including its scale, before
headers, padding, norms and biases. It is not an exact four-bit memory footprint.

All rank-two tensors, including embeddings and an untied output head, use the
selected F16 or Q4_0 representation. Rank-one RMSNorm weights and attention biases
remain F32. Activations, logits and KV cache remain F32. This simple group size
and per-tensor policy make a precise comparison with llama.cpp's pure Q4_0
possible. Larger groups, mixed output precision and importance-matrix or
GPTQ/AWQ calibration were rejected for this milestone: they introduce different
quality/memory tradeoffs and confound the baseline comparison. They are not
implemented or credited as part of this quantizer.

The converter is original C++ code. It follows the declared block representation
and checks against the independently installed baseline; engine code does not
link or copy ggml/llama.cpp. Packed tensors are valid safetensors U8 arrays with
physical shape `[rows, groups, 18]`; namespaced string metadata records the format
version and logical column count. Loader validation reconstructs `[rows, columns]`
only after validating the offsets and packed shape. F16 uses native safetensors
F16. Unknown formats fail explicitly.

`FloatView` decodes on access for the naive CPU reference. Specialized Metal
embedding, matvec and tiled matmul kernels decode directly from packed buffers
inside the operation. Shared immutable weight buffers stay packed for the model
lifetime; there is no persistent F32 unpacked GPU copy. The F16 decoder handles
subnormals through integer bit construction so CPU and GPU do not depend on
different half-arithmetic flush behavior. The original F32 kernels and numerical
thresholds remain unchanged.

The packed load helper accepts row and column coordinates directly. Reconstructing
them from a flattened index introduced redundant integer division for every
weight in an early kernel version. Passing the coordinates already known by
matvec/matmul removes that address-calculation overhead without changing decoded
values, operation order, quantization or tolerances. The kernel fixtures and full
model references are rerun after this change.
Normal half values use an exact hardware conversion after an aligned 16-bit
load. Zero, subnormal and exceptional encodings retain explicit bit handling;
the subnormal fixtures remain mandatory. This reduces decode work without
introducing half-precision accumulation or an assumption about half denormals.

### Loading and model choice

The selected large checkpoint is `Qwen/Qwen2.5-7B-Instruct`, revision
`a09a35458c702b33eeacc393d103063234e8bc28`, with 7,615,616,512 parameters and an
Apache-2.0 license. This is a 7B-class run; it does not satisfy a literal claim
that an 8B checkpoint was run. It uses the already supported Qwen2 architecture:
28 layers, width 3584, 28 query heads, 4 KV heads, head width 128, intermediate
width 18944 and a separate output head. The checkpoint, tokenizer, configuration
and license checksums are in `tools/qwen7b-manifest.json`.

Source shards are converted one at a time. The converter never builds the whole
large model as F32. The engine loads the resulting single safetensors file, and
reads packed payloads directly into shared Metal allocations. Merely mapping the
source does not fault in a second copy of every packed weight. The unquantized
FP16 baseline is derived from the BF16 source; F32 norms/biases and F32 arithmetic
are preserved. A full 7B F32 runtime would exceed this laptop's practical budget
and is not the full-precision baseline used here. Sharded source conversion is
supported; direct sharded runtime loading is not.

The benchmark quantizes **that same FP16 intermediate** in both engines. An early
direct-BF16 Q4 conversion exposed tiny (~1e-37) embedding values: their scales
rounded to half zero, leaving different packed codes from the baseline's prior
FP16 rounding. The per-tensor audit detected this even though a zero scale
reconstructs zero. The original quantizer is retained unchanged; using identical
conversion inputs removes the pipeline discrepancy. Its diagnostic script and
report are preserved rather than silently calling the original bytes identical.

Process peak RSS and Mach physical-footprint high-water marks are both recorded.
The runtime also samples `MTLDevice.currentAllocatedSize` immediately after every
engine allocation, before replaced KV/scratch buffers are released. These are
different counters, not additive components. File-backed mappings may count
differently in RSS and footprint, especially for llama.cpp. None measures total
system memory or proves an absence of page compression or swapping.

### Correctness, quality and timing are separate checks

Exhaustive half encodings, known packed bytes, malformed files, padded rows and
the actual large-model matrix widths have native tests. Packed kernel bounds
remain `atol=1e-4, rtol=1e-5`. New actual-model CPU/Metal/HF checks retain
`atol=1e-3, rtol=1e-4` and require equal argmax IDs. The HF oracle independently
decodes the packed bytes with NumPy, then executes the pinned HF Qwen2 layers in
F32, one layer at a time. This bounds reference memory while retaining HF's
attention/normalization/MLP implementation. A 17-token input checks full prefill,
5-token chunks and one-token chunks; the first three tokens also check the naive
CPU packed path. The original longer F32 CPU/HF/Metal suites remain mandatory.

Those checks measure implementation error on the same weights. Quantization loss
is measured separately: eight independent 256-token windows from a pinned
WikiText-2 excerpt, no BOS, 255 next-token targets per window, full model vocabulary,
F64 log-sum-exp and 2,040 total scored targets. The evaluator's NLL is also checked
against HF logits on a short window. This sample is deliberately fixed and small;
its perplexity is not a full WikiText-2 score or general chat-quality evaluation.

The baseline is the installed llama.cpp build at
`b1b770d90d94cad9e9ea5b993bdbc383a522fb28`. Its pinned converter and quantizer are
used only under `tools/` and for benchmarks. `--pure`, explicit Q4_0 embedding and
output types, and F32 K/V cache types align the precision policy. Per-tensor type,
payload size, differing-byte count and SHA256 audits establish whether the two
representations are actually identical. Matching nominal bit width alone is
insufficient. Numerical kernels, warmups, sampling-time accounting and EOS
handling can still differ; the benchmark metadata states each difference.
llama.cpp reserves a 2048-token context while this engine grows its cache with the
request. F32 K/V storage is checked in the baseline's logs; its internal arithmetic
is not forced to match this engine. These distinctions also limit memory comparisons.

The pinned converter labels vocabulary token 128247 (`</s>`) NORMAL, while the
pinned llama.cpp loader reclassifies that spelling as CONTROL with a warning.
`tools/prepare_gguf_metadata.py` records and makes that exact four-byte metadata
normalization before load. This fixes the compatibility condition rather than
suppressing logging. It changes no tensor, token string, merge or engine tokenizer;
the complete benchmark prompt IDs must still agree. The baseline runtime thus
receives the same token classification it would apply itself. This baseline-only
metadata difference is explicitly recorded, along with GPU offload and KV types.

Both implementations receive checked identical prompt token IDs and fixed output
lengths, at 47/64 and 512/128. The long M3 prompt repeated token fragments whose
joined text re-tokenizes differently, so M4 tokenizes the complete repeated text
before selecting its 512-token prefix. M3's original case is retained in its
unchanged correctness/performance evidence. llama.cpp's binary-file option
preserves the short prompt's final newline; its ordinary file option removes it.

The sustained run loads the 7B Q4 model once, warms a prompt and continuously
starts fresh 47/64 requests for at least 600 seconds. Initial and sustained rates
aggregate complete requests intersecting the first and last 60 seconds, with
actual interval endpoints recorded. Rates divide generated tokens by summed request
durations; inter-request bookkeeping is excluded. Power and `pmset -g therm` observations are
collected during the run. No temperature or GPU clock telemetry is available in
this evidence, so throughput changes alone do not justify thermal throttling.
The soak follows the other measurements without an idle cooldown; its initial
interval is not a claim about a cold machine.

References: [Qwen2.5 report](https://arxiv.org/abs/2412.15115),
[safetensors format](https://github.com/huggingface/safetensors),
[llama.cpp baseline](https://github.com/ggml-org/llama.cpp/tree/b1b770d90d94cad9e9ea5b993bdbc383a522fb28),
[WikiText](https://arxiv.org/abs/1609.07843).

The final selected measurements and byte audits are in `bench/results/milestone4/`.
At 47/64, Q4 measured 6.272 total tokens/s and 4.093 GiB
peak physical footprint, versus 5.933 tokens/s and
14.298 GiB for FP16. The baseline remained faster.

## November 19 perf-q4: diagnosis before changing the kernel

The session started from `967c625` on `perf-q4`. `pmset` reported **Battery
Power**, Low Power Mode off, rather than the requested AC power. These new
diagnostics are labelled battery runs and cannot establish an AC result. The
historical milestone-4 AC measurements remain separate. No power setting was
changed. Preflight, raw profiles and summaries live in `bench/results/perf-q4/`.

`decode_profile` loads the real pinned Qwen2.5-7B weights, prefills the unchanged
47-token prompt, and profiles its next one-token decode. There is one warmup and
three measured repetitions; each profiled result must match an uninstrumented
decode bit for bit. The M5 reports stage counter sampling but no dispatch counter
sampling. An initial stage-counter experiment had overlapping encoder intervals,
so summing those intervals would double-count work. Its initial conversion also
incorrectly treated Metal's CPU nanoseconds as Mach ticks. Neither is used for
the analysis. The retained profiler instead submits each actual operation in its
own command buffer and reads `GPUStartTime/GPUEndTime` after completion. This
isolates dispatches and excludes CPU submit/wait, but changes scheduling/cache
residency and includes GPU command overhead. It is diagnostic, not the throughput
benchmark. Normal execution still uses one command buffer and one CPU wait.

Before any matvec change, median sums across one decode step were:

| Kernel | Dispatches | Q4 GPU ms | FP16 GPU ms |
|---|---:|---:|---:|
| Embedding | 1 | 0.002333 | 0.003125 |
| RMSNorm | 57 | 0.434792 | 0.479916 |
| Matvec | 197 | 136.737958 | 148.783625 |
| RoPE | 56 | 0.118042 | 0.169458 |
| KV append | 28 | 0.040208 | 0.040958 |
| Attention scores | 28 | 0.163125 | 0.163917 |
| Softmax | 28 | 0.088083 | 0.087875 |
| Attention values | 28 | 0.273375 | 0.273250 |
| Residual add | 56 | 0.090125 | 0.104209 |
| SwiGLU | 28 | 0.068792 | 0.085042 |

The median total of the dispatch times is 138.051583 ms for Q4 and 150.709583 ms
for FP16; independently taking each row's median need not sum to that total.
Uninstrumented whole-decode host latency is 138.390916 ms and 152.078458 ms,
respectively. Thus projections dominate this short-context Q4 workload; attention
and sampling cannot explain most of the historical gap.

The 197 matvecs read 7,070,285,824 matrix weights per token: the seven projections
in each of 28 layers plus the vocabulary head. They do not scan the entire
embedding table. Q4 reads **3,977,035,776 weight bytes**, including its 18-byte
blocks; FP16 reads **14,140,571,648 weight bytes**. Adding the distinct input vector
and bias bytes used by each dispatch gives **3,982,096,384** and
**14,145,632,256** read-payload bytes. Dividing by the measured matvec GPU time
gives **29.085 / 29.122 GB/s** for Q4 weight/payload bandwidth and
**95.041 / 95.075 GB/s** for FP16. GB is decimal. Output writes are excluded.
These are achieved useful-payload rates, not measurements of physical DRAM
transactions: repeated lane loads may hit caches, and no DRAM counter was
collected. Counting every scalar load as a DRAM read would be misleading.

Q4 transfers 3.556 times fewer weight bytes but its matvec is only 1.088 times
faster here. The old kernel uses one SIMD group per row, four rows per threadgroup,
and handles one weight per lane per iteration. All 32 lanes repeatedly load and
convert the same scale, and pairs of lanes read the same code byte for its two
nibbles. It performs address arithmetic and conditional half decoding for every
weight, with a long scalar accumulation chain. The measured bandwidth difference
and source inspection support an instruction/dependency bottleneck in the Q4
unpacking path, rather than exhaustion of the bandwidth already demonstrated by
FP16. They do not identify an exact hardware execution-unit utilization.

The next experiment will assign packed-block fragments to lanes, load code pairs
with aligned 16-bit reads, decode their low/high nibbles in registers, amortize
scale conversion, and retain SIMD-group reduction. It will preserve FP32
reconstruction and accumulation, half-subnormal handling, the packed layout,
and every existing tolerance/case. No speedup is claimed until the unchanged
acceptance suite and same-power before/after workloads pass.

Rerun profiles with `build/release/decode_profile MODEL_DIR
bench/results/milestone4/short-ids.json OUTPUT_DIR`, then
`ruby bench/summarize_decode_profile.rb OUTPUT_DIR`. The `--decode-only` option
on the milestone-4 measurement script selects its original Q4 workloads and
baseline commands without perplexity/FP16 throughput/soak. Its default still
requires AC. Explicit `--battery` labels and requires battery power for every
observation; it never silently substitutes battery results for AC validation.

### Packed-block matvec experiment

The candidate assigns eight lanes to each 32-weight block. Each lane reads one
aligned `ushort` containing two code bytes and reconstructs four weights into
FP32 registers. Four independent accumulators shorten the dependency chains;
one SIMD group handles two adjacent output rows with shared input fragments.
Four SIMD groups give eight output rows per 128-thread group. `packed_float2`
input reads permit an odd float offset; Q4's 18-byte blocks guarantee only
two-byte alignment, so casting the codes to four-byte `uint` loads was rejected.
Widths not divisible by 32 retain the original scalar path. FP16, F32 and tiled
prefill kernels are unchanged. The vocabulary projection also benefits, including
the final-row matvec performed after prefill.

The pinned local llama.cpp source was studied for ideas, specifically
[`block_q_n_dot_y` and `mul_vec_q_n_f32_impl`](https://github.com/ggml-org/llama.cpp/blob/b1b770d90d94cad9e9ea5b993bdbc383a522fb28/ggml/src/ggml-metal/kernels/mul_mv.metal).
The general ideas adapted are paired 16-bit code loads, reusing input values
across output rows, and SIMD-group reduction. This implementation was written
independently: its lane/block mapping, four-value register reconstruction,
subnormal-safe scale decoding and accumulation order differ. It does not copy
the baseline's masked dot-product algebra or move scale multiplication outside
the dot product. Keeping `(code-8)*scale` in FP32 before multiplying by the input
preserves the decoded-weight semantics. Reduction order still changes and must
pass the original CPU packed tolerances and model/greedy checks.

The original 140 packed fixtures and their RNG stream remain unchanged. Added
checks cover small block counts, partial output groups, odd input offsets, bias,
half-subnormal scales and output guard values at the real 7B matrix widths.

### Validation, tuning and measured outcome

The selected 128-thread configuration has a median summed Q4 matvec time of
40.957917 ms (samples 40.957917, 40.792375, 41.230916), versus the 256-thread
experiment's 40.776542 ms (41.725750, 40.776542, 40.719125). Both pass all 308
packed checks. These overlapping samples do not establish a benefit from
doubling the threadgroup size, so the final kernel retains 128 threads.
The chosen kernel's weight/payload rates are 97.101/97.224 GB/s. The byte
counts are unchanged. Its uninstrumented one-step host median is 42.033875 ms.

The full acceptance command and both large-model reference suites pass with
zero warnings. The audit checks original test sources, appended-case-only
changes, unchanged tolerances, actual greedy sequences, benchmark command
equality, hardware/power equality, unchanged model hashes and fresh tensor
byte audits. Human review and quizzes remain pending.

| Model | Prompt/output | Before decode tok/s | After decode tok/s | Speedup | llama.cpp rerun decode tok/s | After total tok/s |
|---|---:|---:|---:|---:|---:|---:|
| Qwen 0.5B | 47/64 | 89.316 | 222.186 | 2.488x | 273.996 | 176.077 |
| Qwen 0.5B | 512/128 | 85.013 | 196.658 | 2.313x | 222.557 | 80.010 |
| Qwen 7B | 47/64 | 7.251 | 23.550 | 3.248x | 27.557 | 15.973 |
| Qwen 7B | 512/128 | 7.145 | 20.815 | 2.913x | 24.108 | 6.187 |

All four decode workloads improved, so the kernel change is retained. The
7B short decode gap to the rerun baseline is 1.17×; the long gap is
1.16×. Long-prompt total throughput remains limited by the unchanged
generic tiled prefill path. The original diagnosis establishes that matvec
unpacking dominated short-context Q4 decode, but the remaining performance
difference is not assigned to specific llama.cpp optimizations without
further profiling. No bonus architecture/precision changes were introduced.

The engine and baseline used the same Battery Power observations and Low
Power Mode off. There was no controlled cooldown or GPU clock/temperature
telemetry. The requested AC condition remains unmet, so these results must
not be represented as AC validation or mixed with the earlier AC numbers.
The result summaries are reproducible from the raw JSON with
`ruby bench/summarize_perf_q4.rb`; `ruby bench/audit_perf_q4.rb` verifies the
completed checks and explicitly reports the unmet AC condition.
