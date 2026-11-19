| Model | Prompt/output | Before decode tok/s | After decode tok/s | Speedup | llama.cpp rerun decode tok/s | After total tok/s |
|---|---:|---:|---:|---:|---:|---:|
| small | 47/64 | 89.316 | 222.186 | 2.488x | 273.996 | 176.077 |
| small | 512/128 | 85.013 | 196.658 | 2.313x | 222.557 | 80.010 |
| big | 47/64 | 7.251 | 23.550 | 3.248x | 27.557 | 15.973 |
| big | 512/128 | 7.145 | 20.815 | 2.913x | 24.108 | 6.187 |
