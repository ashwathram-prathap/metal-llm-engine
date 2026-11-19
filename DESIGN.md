# Design

## Scope and dependency boundary

The current engine implements GPT-2 and Qwen2.5 inference on one CPU thread. C++20 owns file parsing,
tokenization, model arithmetic, and generation. nlohmann/json parses JSON; PCRE2
only performs Unicode pre-tokenization. Neither is an ML library. PyTorch and
Transformers are isolated in `tools/reference.py`; the engine never links them.
Metal, quantization, and parallel execution remain subsequent work. The sections
through "Sources" record the milestone-1 design; the milestone-2 section below
supersedes its original cache, precision-format and architecture boundaries.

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
