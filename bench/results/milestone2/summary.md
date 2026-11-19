| Model / mode | Prompt / output tokens | Overall tokens/s | First token (ms) | Decode tokens/s | Peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| gpt2-short-uncached | 5 / 8 | 5.75 | 116.26 | 5.49 | 494.0 |
| gpt2-short-cached | 5 / 8 | 16.96 | 116.35 | 19.70 | 491.5 |
| gpt2-long-uncached | 512 / 128 | 0.08 | 10422.87 | 0.08 | 608.5 |
| gpt2-long-cached | 512 / 128 | 7.02 | 10415.26 | 16.24 | 600.6 |
| qwen-chat-cached | 47 / 64 | 1.44 | 15600.57 | 2.19 | 2869.3 |

Qwen: 51810176 compared logits, maximum absolute error 0.000675201416; 82 normal and 82 plain-text tokenizer cases.
GPT-2 cached/uncached overall speed ratios: short 2.95x, long 85.11x.
