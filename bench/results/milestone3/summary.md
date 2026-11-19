# Milestone 3 evidence

Status: gpu_acceptance_blocked. Milestone complete: false.

## Generation measurements

| Case | Prompt/output | Overall tokens/s | First token ms | Decode tokens/s |
| --- | ---: | ---: | ---: | ---: |
| gpt2-short-uncached-cpu | 5/8 | 11.2458 | 59.47 | 10.7379 |
| qwen-short-cpu | 47/64 | 2.9381 | 7703.02 | 4.4735 |
| qwen-short-metal | 47/64 | blocked | blocked | blocked |
| qwen-long-cpu | 512/128 | 1.1135 | 85384.62 | 4.2924 |
| qwen-long-metal | 512/128 | blocked | blocked | blocked |

GPT-2 historical median: 11.2291 tokens/s; current: 11.2458.
Same rate rounded to two decimals: false.
Historical median inside current three-sample range: false.
No causal power or thermal claim follows from these measurements.

## Per-kernel GPU timings

Unavailable: Metal GPU unavailable: MTLCreateSystemDefaultDevice returned null (no CPU fallback). No kernel timing values are estimated.

Isolated warmed GPU command-buffer timing, distinct from full inference. Capture review remains pending.
