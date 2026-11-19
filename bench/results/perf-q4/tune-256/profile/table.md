| Kernel | Dispatches | Summed GPU ms (median) | Matrix bytes | Read payload bytes | Weight GB/s | Payload GB/s |
|---|---:|---:|---:|---:|---:|---:|
| embedding_q4 | 1 | 0.002333 | - | - | - | - |
| rmsnorm | 57 | 0.433625 | - | - | - | - |
| matvec_block_q4 | 197 | 40.776542 | 3977035776 | 3982096384 | 97.532 | 97.657 |
| rope | 56 | 0.117833 | - | - | - | - |
| kv_append | 28 | 0.040625 | - | - | - | - |
| attention_scores | 28 | 0.163208 | - | - | - | - |
| softmax_rows | 28 | 0.089042 | - | - | - | - |
| attention_values | 28 | 0.273625 | - | - | - | - |
| residual_add | 56 | 0.089292 | - | - | - | - |
| swiglu | 28 | 0.069625 | - | - | - | - |
