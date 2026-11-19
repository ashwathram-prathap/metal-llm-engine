The fixed sample is the first 16,384 Unicode characters of WikiText-2's test
split at the pinned `pytorch/examples` revision in `wikitext-2.json`. It retains
the original whitespace, unknown-word markers, and tokenization artifacts.
`bench/prepare_milestone4.rb` selects the first 2,048 Qwen tokens and makes eight
independent 256-token windows. Each window scores 255 next-token targets without
a beginning-of-sequence token. This is a small quality regression sample, not a
full WikiText-2 benchmark or a general model-quality claim.

Attribution: Wikipedia contributors (Robert Boulter and Du Fu articles), the
WikiText dataset by Stephen Merity et al., and the PyTorch examples mirror.
Wikipedia-derived text is distributed under
[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
See [Pointer Sentinel Mixture Models](https://arxiv.org/abs/1609.07843).
The sample is truncated; it has no other textual changes. The manifest records
the full source SHA256, exact Git revision and sample SHA256.
