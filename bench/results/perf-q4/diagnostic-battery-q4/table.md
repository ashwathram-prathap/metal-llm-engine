| Kernel | Dispatches | Summed GPU ms (median) | Matrix bytes | Read payload bytes | Weight GB/s | Payload GB/s |
|---|---:|---:|---:|---:|---:|---:|
| embedding_q4 | 1 | 0.002333 | - | - | - | - |
| rmsnorm | 57 | 0.434792 | - | - | - | - |
| matvec_q4 | 197 | 136.737958 | 3977035776 | 3982096384 | 29.085 | 29.122 |
| rope | 56 | 0.118042 | - | - | - | - |
| kv_append | 28 | 0.040208 | - | - | - | - |
| attention_scores | 28 | 0.163125 | - | - | - | - |
| softmax_rows | 28 | 0.088083 | - | - | - | - |
| attention_values | 28 | 0.273375 | - | - | - | - |
| residual_add | 56 | 0.090125 | - | - | - | - |
| swiglu | 28 | 0.068792 | - | - | - | - |
