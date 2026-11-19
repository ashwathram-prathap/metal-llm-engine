# Milestone 3 evidence

Status: verified_human_review_pending. Implementation/verification complete: true.

## Generation measurements

| Case | Prompt/output | Overall tokens/s | First token ms | Decode tokens/s |
| --- | ---: | ---: | ---: | ---: |
| gpt2-short-uncached-cpu | 5/8 | 11.2819 | 59.24 | 10.7716 |
| qwen-short-cpu | 47/64 | 2.9093 | 7776.00 | 4.4281 |
| qwen-short-metal | 47/64 | 53.2908 | 68.05 | 55.6076 |
| qwen-long-cpu | 512/128 | 1.1055 | 85845.94 | 4.2494 |
| qwen-long-metal | 512/128 | 40.7439 | 781.21 | 53.8012 |

GPT-2 historical median: 11.2291 tokens/s; current: 11.2819.
Same rate rounded to two decimals: false.
Historical median inside current three-sample range: false.
No causal power or thermal claim follows from these measurements.

## Per-kernel GPU timings

| Kernel | Phase | Prompt/output | Median GPU ms/dispatch |
| --- | --- | ---: | ---: |
| matmul | prefill | 47/64 | 0.674608 |
| rmsnorm | prefill | 47/64 | 0.003083 |
| rope | prefill | 47/64 | 0.002167 |
| kv_append | prefill | 47/64 | 0.003917 |
| attention_scores | prefill | 47/64 | 0.046808 |
| softmax | prefill | 47/64 | 0.021525 |
| attention_values | prefill | 47/64 | 0.080975 |
| swiglu | prefill | 47/64 | 0.006800 |
| residual_add | prefill | 47/64 | 0.001842 |
| matvec | decode-at-prompt-length | 47/64 | 0.114633 |
| rmsnorm | decode-at-prompt-length | 47/64 | 0.002533 |
| rope | decode-at-prompt-length | 47/64 | 0.001150 |
| kv_append | decode-at-prompt-length | 47/64 | 0.000842 |
| attention_scores | decode-at-prompt-length | 47/64 | 0.002650 |
| softmax | decode-at-prompt-length | 47/64 | 0.002058 |
| attention_values | decode-at-prompt-length | 47/64 | 0.002942 |
| swiglu | decode-at-prompt-length | 47/64 | 0.000950 |
| residual_add | decode-at-prompt-length | 47/64 | 0.000783 |
| matmul | prefill | 512/128 | 7.070400 |
| rmsnorm | prefill | 512/128 | 0.017125 |
| rope | prefill | 512/128 | 0.011325 |
| kv_append | prefill | 512/128 | 0.002842 |
| attention_scores | prefill | 512/128 | 5.273433 |
| softmax | prefill | 512/128 | 0.257142 |
| attention_values | prefill | 512/128 | 1.910700 |
| swiglu | prefill | 512/128 | 0.196633 |
| residual_add | prefill | 512/128 | 0.026417 |
| matvec | decode-at-prompt-length | 512/128 | 0.118242 |
| rmsnorm | decode-at-prompt-length | 512/128 | 0.002375 |
| rope | decode-at-prompt-length | 512/128 | 0.001175 |
| kv_append | decode-at-prompt-length | 512/128 | 0.000867 |
| attention_scores | decode-at-prompt-length | 512/128 | 0.016108 |
| softmax | decode-at-prompt-length | 512/128 | 0.002483 |
| attention_values | decode-at-prompt-length | 512/128 | 0.008058 |
| swiglu | decode-at-prompt-length | 512/128 | 0.000950 |
| residual_add | decode-at-prompt-length | 512/128 | 0.000767 |

Isolated warmed GPU command-buffer timing, distinct from full inference.
Frame capture review: pending. Human review, hands-on change and quiz remain pending.
