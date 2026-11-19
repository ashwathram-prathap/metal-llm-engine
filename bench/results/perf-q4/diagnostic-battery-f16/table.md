| Kernel | Dispatches | Summed GPU ms (median) | Matrix bytes | Read payload bytes | Weight GB/s | Payload GB/s |
|---|---:|---:|---:|---:|---:|---:|
| embedding_f16 | 1 | 0.003125 | - | - | - | - |
| rmsnorm | 57 | 0.479916 | - | - | - | - |
| matvec_f16 | 197 | 148.783625 | 14140571648 | 14145632256 | 95.041 | 95.075 |
| rope | 56 | 0.169458 | - | - | - | - |
| kv_append | 28 | 0.040958 | - | - | - | - |
| attention_scores | 28 | 0.163917 | - | - | - | - |
| softmax_rows | 28 | 0.087875 | - | - | - | - |
| attention_values | 28 | 0.273250 | - | - | - | - |
| residual_add | 56 | 0.104209 | - | - | - | - |
| swiglu | 28 | 0.085042 | - | - | - | - |
