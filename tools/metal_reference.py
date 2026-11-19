#!/usr/bin/env python3
"""Unchanged logit bounds: Metal versus this engine's CPU and HF eager CPU F32."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np
import torch
from transformers import Qwen2ForCausalLM

ATOL, RTOL = 1e-3, 1e-4  # Fixed before GPU evaluation; same bounds as milestone 2.


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--cpu-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((Path(__file__).parent / "qwen2-manifest.json").read_text())
    report = {"model": manifest["model"], "revision": manifest["revision"], "atol": ATOL, "rtol": RTOL,
              "checkpoint_precision": "BF16", "runtime_precision": "F32", "metal_reduction_precision": "F32",
              "cpu_reduction_precision": "F64", "reference": "HF eager CPU F32", "cases": [], "generation": [],
              "passed": False}

    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    def run(backend, command, *options):
        result = subprocess.run([str(args.engine), command, "--model", str(args.model), "--backend", backend,
                                 *map(str, options)], capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(result.stderr.strip().replace(str(Path.cwd()) + "/", ""))
        return json.loads(result.stdout)

    def compare(name, actual, expected):
        difference = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
        allowance = ATOL + RTOL * np.abs(expected.astype(np.float64))
        row = {"name": name, "compared_logits": int(actual.size), "max_abs_error": float(difference.max()),
               "max_tolerance_fraction": float((difference / allowance).max()),
               "violations": int(np.count_nonzero(~np.isfinite(actual) | (difference > allowance))),
               "argmax_mismatches": int(np.count_nonzero(actual.argmax(axis=-1) != expected.argmax(axis=-1)))}
        report["cases"].append(row)
        save()
        assert row["violations"] == 0 and row["argmax_mismatches"] == 0, row
        print(f"PASS {name}: {actual.size} logits, max error {row['max_abs_error']:.9g}", flush=True)

    try:
        # A failed device lookup is an acceptance failure, never a skip or CPU fallback.
        with tempfile.TemporaryDirectory(prefix="metal-reference-") as temporary:
            scratch = Path(temporary)
            ids_file, logits_file = scratch / "ids.json", scratch / "logits.f32"
            ids_file.write_text("[9707]")
            run("metal", "logits", "--ids", ids_file, "--output", logits_file)
            for name, expected in manifest["files"].items():
                digest = hashlib.sha256()
                with (args.model / name).open("rb") as source:
                    for block in iter(lambda: source.read(1024 * 1024), b""):
                        digest.update(block)
                assert digest.hexdigest() == expected, f"Unpinned model asset: {name}"
            cpu_report = json.loads(args.cpu_report.read_text())
            assert cpu_report["passed"] and cpu_report["revision"] == manifest["revision"]
            assert cpu_report["atol"] == ATOL and cpu_report["rtol"] == RTOL
            assert len(cpu_report["logit_cases"]) == 6, "The complete CPU input set is required"
            scenarios = [row["token_ids"] for row in cpu_report["logit_cases"]]
            scenarios.append((scenarios[-1] * 2)[:512])
            report["prompt_token_ids"] = scenarios
            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)
            model = Qwen2ForCausalLM.from_pretrained(args.model, local_files_only=True,
                torch_dtype=torch.float32, attn_implementation="eager").eval()
            with torch.inference_mode():
                for index, ids in enumerate(scenarios):
                    ids_file.write_text(json.dumps(ids))
                    metadata = run("metal", "logits", "--ids", ids_file, "--all", "true", "--output", logits_file)
                    actual = np.fromfile(logits_file, dtype="<f4").reshape(len(ids), model.config.vocab_size)
                    assert metadata["rows"] == len(ids)
                    run("cpu", "logits", "--ids", ids_file, "--all", "true", "--output", logits_file)
                    cpu = np.fromfile(logits_file, dtype="<f4").reshape(actual.shape)
                    compare(f"case-{index}-metal-vs-cpu", actual, cpu)
                    hf = model(torch.tensor([ids]), use_cache=False).logits[0].numpy()
                    compare(f"case-{index}-metal-vs-hf", actual, hf)
                    run("metal", "logits", "--ids", ids_file, "--all", "true", "--chunk-size", 64 if len(ids) > 256 else 2,
                        "--output", logits_file)
                    chunked = np.fromfile(logits_file, dtype="<f4").reshape(actual.shape)
                    compare(f"case-{index}-chunked-vs-cpu", chunked, cpu)
                    compare(f"case-{index}-chunked-vs-hf", chunked, hf)
                    run("metal", "logits", "--ids", ids_file, "--output", logits_file)
                    compare(f"case-{index}-last-vs-cpu", np.fromfile(logits_file, dtype="<f4"), cpu[-1])
                    del actual, cpu, hf, chunked
                for index, previous in zip([1, 4, 5], cpu_report["generation"]):
                    ids = scenarios[index]
                    ids_file.write_text(json.dumps(ids))
                    count = previous["requested_output_tokens"]
                    options = ["--ids", ids_file, "--max-new-tokens", count, "--json", "true"]
                    cpu = run("cpu", "generate", *options)["samples"][0]["generated_ids"]
                    cached = run("metal", "generate", *options)["samples"][0]["generated_ids"]
                    full = run("metal", "generate", *options, "--cache", "false")["samples"][0]["generated_ids"]
                    row = {"prompt_tokens": len(ids), "requested_output_tokens": count, "cpu_ids": cpu,
                           "metal_ids": cached, "metal_uncached_ids": full, "hf_ids": previous["generated_ids"]}
                    report["generation"].append(row)
                    save()
                    assert cpu == cached == full == previous["generated_ids"], row
            report["passed"] = True
    except Exception as error:
        report["error"] = str(error).replace(str(Path.cwd()) + "/", "")
        save()
        raise
    save()
    print("PASS Metal/CPU/HF logits, chunked cache, and greedy agreement", flush=True)


if __name__ == "__main__":
    main()
