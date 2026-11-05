# Design

## Scope and dependency boundary

Milestone 1 implements GPT-2 inference on one CPU thread. C++20 owns file parsing,
tokenization, model arithmetic, and generation. nlohmann/json parses JSON; PCRE2
only performs Unicode pre-tokenization. Neither is an ML library. PyTorch and
Transformers are isolated in `tools/reference.py`; the engine never links them.
Metal, modern model architectures, quantization, caching, and parallel execution
are subsequent work subject to review, not part of this implementation.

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
