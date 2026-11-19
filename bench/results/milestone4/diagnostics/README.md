These are pre-alignment diagnostics, not selected acceptance results. The
original direct-BF16 Q4 directory was retained as
`models/qwen2.5-7b-instruct-q4_0-direct-bf16` (ignored by Git). Its initial report
names the directory before that rename. Reproduce the diagnostic with
`tools/explain_quantization_difference.py`, after generating that direct-BF16
conversion. The accepted comparison quantizes the same FP16 intermediate in
both engines and verifies every tensor payload byte for byte.

The preliminary full-suite log remains in
`bench/runs/milestone4-20261119/full-suite-initial.txt`. It is not a pass: editing
its shell script during execution caused a shell read-offset failure after the
original GPU comparisons. The selected `verification.txt` is a fresh complete
run with frozen scripts and exit code zero.
