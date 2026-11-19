| Kernel | Dispatches | Summed GPU ms (median) | Matrix bytes | Read payload bytes | Weight GB/s | Payload GB/s |
|---|---:|---:|---:|---:|---:|---:|
| embedding_q4 | 1 | 0.002375 | - | - | - | - |
| rmsnorm | 57 | 0.479500 | - | - | - | - |
| matvec_block_q4 | 197 | 40.957917 | 3977035776 | 3982096384 | 97.101 | 97.224 |
| rope | 56 | 0.117958 | - | - | - | - |
| kv_append | 28 | 0.040625 | - | - | - | - |
| attention_scores | 28 | 0.504208 | - | - | - | - |
| softmax_rows | 28 | 0.088333 | - | - | - | - |
| attention_values | 28 | 0.272125 | - | - | - | - |
| residual_add | 56 | 0.121417 | - | - | - | - |
| swiglu | 28 | 0.069083 | - | - | - | - |
