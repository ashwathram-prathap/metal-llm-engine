"""Offline GPT-2 correctness oracle. ML libraries are confined to this tool."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import tempfile

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np
import torch
import transformers
from transformers import GPT2LMHeadModel, GPT2Tokenizer

# Fixed before the first engine/reference comparison. Do not tune to passing data.
ATOL = 1e-3
RTOL = 1e-4


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    engine = str(args.engine.resolve())
    model_dir = str(args.model.resolve())
    manifest = json.loads((Path(__file__).parent / "gpt2-manifest.json").read_text())
    for name, expected_hash in manifest["files"].items():
        digest = hashlib.sha256()
        with (args.model / name).open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        assert digest.hexdigest() == expected_hash, f"Unpinned model asset: {name}"
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    tokenizer = GPT2Tokenizer.from_pretrained(model_dir, local_files_only=True)

    def run(command, *options):
        completed = subprocess.run([engine, command, "--model", model_dir, *map(str, options)],
                                   capture_output=True, text=True)
        if completed.returncode:
            raise RuntimeError(f"Engine {command} failed: {completed.stderr}")
        return json.loads(completed.stdout)

    cases = ["", "Hello, world!", "Hello", " Hello", "  trailing spaces   ",
             "\n\nHello\tworld\r\n", "I'm we've WE'RE isn't", "café naïve 日本語 👋🏽",
             "a<|endoftext|>b", "<|endoftext|><|endoftext|>",
             "1,234.50 + ½ = १२३", "a\u00a0b\u2003c\u2028d", "e\u0301 é",
             "\u0001\u000b\u000c\u001c\u0085\ufeff", "a" * 200, " " * 80]
    random_source = random.Random(7)
    alphabet = list("abc ABC0123!?\t\n'") + ["é", "日", "🙂", "\u2009"]
    cases += ["".join(random_source.choices(alphabet, k=random_source.randrange(1, 100))) for _ in range(40)]
    for text in cases:
        result = run("tokenize", "--prompt", text)
        expected = tokenizer.encode(text, add_special_tokens=False)
        assert result["ids"] == expected, ("token IDs differ", repr(text), result["ids"], expected)
        assert result["decoded"] == text, ("roundtrip differs", repr(text))
    print(f"Tokenizer: {len(cases)} reference cases passed", flush=True)

    fp32_model = GPT2LMHeadModel.from_pretrained(model_dir, local_files_only=True,
        torch_dtype=torch.float32, attn_implementation="eager").eval()
    # The long repetitive case exposed rounding in HF's own F32 path. Keep the
    # original short F32 checks, and compare the full suite against a wider oracle
    # without changing tolerance or weight values. Report both, including failures
    # of the supplementary long F32 comparison; never silently loosen acceptance.
    model = GPT2LMHeadModel.from_pretrained(model_dir, local_files_only=True,
        torch_dtype=torch.float64, attn_implementation="eager").eval()
    scenarios = [tokenizer.encode(text) for text in [
        "Hello", "The capital of France is", "A small inference engine runs on my laptop.",
        "Line one.\nLine two: café 日本語."]]
    scenarios.append([random_source.randrange(tokenizer.vocab_size) for _ in range(17)])
    scenarios.append(tokenizer.encode("The engine reads weights from a memory-mapped file. " * 8)[:64])
    results = []
    with tempfile.TemporaryDirectory(prefix="gpt2-reference-") as scratch:
        scratch = Path(scratch)
        ids_file, logits_file = scratch / "ids.json", scratch / "logits.f32"
        with torch.inference_mode():
            for case, ids in enumerate(scenarios):
                ids_file.write_text(json.dumps(ids))
                metadata = run("logits", "--ids", ids_file, "--all", "true", "--output", logits_file)
                input_ids = torch.tensor([ids])
                expected = model(input_ids, use_cache=False).logits[0].numpy()
                fp32 = fp32_model(input_ids, use_cache=False).logits[0].numpy().astype(np.float64)
                actual = np.fromfile(logits_file, dtype="<f4").reshape(len(ids), tokenizer.vocab_size)
                assert metadata["rows"] == len(ids)
                assert np.isfinite(actual).all(), "nonfinite engine logits"
                difference = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
                allowance = ATOL + RTOL * np.abs(expected.astype(np.float64))
                violations = int(np.count_nonzero(difference > allowance))
                record = {"case": case, "token_ids": ids, "tokens": len(ids), "compared_logits": int(actual.size),
                          "max_abs_error": float(difference.max()), "mean_abs_error": float(difference.mean()),
                          "max_tolerance_fraction": float((difference / allowance).max()), "violations": violations,
                          "worst_position": int(np.unravel_index(difference.argmax(), difference.shape)[0]),
                          "engine_forward_ms": metadata["forward_ms"]}
                f32_error = np.abs(actual.astype(np.float64) - fp32)
                f32_allowance = ATOL + RTOL * np.abs(fp32)
                record["hf_fp32_comparison"] = {
                    "required": case < 5,
                    "max_abs_error": float(f32_error.max()),
                    "violations": int(np.count_nonzero(f32_error > f32_allowance)),
                    "max_tolerance_fraction": float((f32_error / f32_allowance).max()),
                    "hf_fp32_vs_fp64_max_abs_error": float(np.abs(fp32 - expected).max())}
                if case < 5:
                    assert record["hf_fp32_comparison"]["violations"] == 0, record
                    assert np.array_equal(actual.argmax(axis=1), fp32.argmax(axis=1)), "F32 argmax differs"
                else:
                    print(f"Supplementary HF F32 case {case}: {record['hf_fp32_comparison']}", flush=True)
                results.append(record)
                assert violations == 0, record
                assert np.array_equal(actual.argmax(axis=1), expected.argmax(axis=1)), "argmax differs"
                run("logits", "--ids", ids_file, "--output", logits_file)
                np.testing.assert_array_equal(np.fromfile(logits_file, dtype="<f4"), actual[-1])
                print(f"Logits case {case}: max abs error {record['max_abs_error']:.6g}, {violations} violations", flush=True)

            # Future tokens must not change any earlier output row.
            prefix = scenarios[2][:3]
            ids_file.write_text(json.dumps(prefix))
            run("logits", "--ids", ids_file, "--all", "true", "--output", logits_file)
            actual_prefix = np.fromfile(logits_file, dtype="<f4").reshape(3, tokenizer.vocab_size)
            expected_prefix = model(torch.tensor([scenarios[2]]), use_cache=False).logits[0, :3].numpy()
            np.testing.assert_allclose(actual_prefix, expected_prefix, atol=ATOL, rtol=RTOL)

            generation = []
            for text in ["The capital of France is", "Once upon a time"]:
                ids = tokenizer.encode(text)
                expected_ids = []
                for _ in range(8):
                    logits = model(torch.tensor([ids + expected_ids]), use_cache=False).logits[0, -1]
                    next_id = int(torch.argmax(logits))
                    expected_ids.append(next_id)
                    if next_id == tokenizer.eos_token_id:
                        break
                actual = run("generate", "--prompt", text, "--max-new-tokens", 8, "--json", "true")
                assert actual["samples"][0]["generated_ids"] == expected_ids, "greedy continuation differs"
                fp32_ids = []
                for _ in range(8):
                    next_id = int(torch.argmax(fp32_model(torch.tensor([ids + fp32_ids]), use_cache=False).logits[0, -1]))
                    fp32_ids.append(next_id)
                    if next_id == tokenizer.eos_token_id:
                        break
                assert fp32_ids == expected_ids, "F32/F64 reference continuations differ"
                generation.append({"prompt": text, "generated_ids": expected_ids,
                                   "generated_text": tokenizer.decode(expected_ids)})
            empty = run("generate", "--prompt", "Hello", "--max-new-tokens", 0, "--json", "true")
            assert empty["samples"][0]["generated_ids"] == []
            for options in [("--prompt", ""), ("--prompt", "Hello", "--max-new-tokens", "1024"),
                            ("--prompt", "Hello", "--max-new-tokens", "-1"),
                            ("--prompt", "Hello", "--json", "yes"),
                            ("--prompt", "Hello", "--unknown", "1"),
                            ("--prompt", "Hello", "--prompt", "again")]:
                failed = subprocess.run([engine, "generate", "--model", model_dir, *options], capture_output=True)
                assert failed.returncode != 0, "invalid generation request accepted"

            # Real CLI EOS and context-boundary tests on a tiny deterministic
            # checkpoint. It uses the genuine tokenizer, but is not a benchmark.
            tiny_dir = scratch / "tiny"
            tiny_dir.mkdir()
            for name in ["vocab.json", "merges.txt", "tokenizer_config.json"]:
                shutil.copyfile(args.model / name, tiny_dir / name)
            tiny = GPT2LMHeadModel(transformers.GPT2Config(n_embd=4, n_head=2,
                n_layer=1, n_positions=4, vocab_size=tokenizer.vocab_size))
            for parameter in tiny.parameters():
                parameter.zero_()
            for name, parameter in tiny.named_parameters():
                if "ln_" in name and name.endswith("weight"):
                    parameter.fill_(1)
            tiny.transformer.wte.weight[tokenizer.eos_token_id] = torch.tensor([1., -1., 0., 0.])
            tiny.save_pretrained(tiny_dir, safe_serialization=True)
            def tiny_run(command, *options):
                return subprocess.run([engine, command, "--model", str(tiny_dir), *map(str, options)],
                                      capture_output=True, text=True)
            eos = tiny_run("generate", "--prompt", tokenizer.eos_token,
                           "--max-new-tokens", 3, "--json", "true")
            assert eos.returncode == 0, eos.stderr
            assert json.loads(eos.stdout)["samples"][0]["generated_ids"] == [tokenizer.eos_token_id]
            eos_text = tiny_run("generate", "--prompt", tokenizer.eos_token, "--max-new-tokens", 3)
            assert eos_text.returncode == 0 and eos_text.stdout == "\n", eos_text
            for ids, valid in [([0, 1, 2, 3], True), ([0] * 5, False), ([-1], False),
                               ([tokenizer.vocab_size], False), ([1.5], False), ([], False)]:
                ids_file.write_text(json.dumps(ids))
                checked = tiny_run("logits", "--ids", ids_file, "--output", logits_file)
                assert (checked.returncode == 0) == valid, (ids, checked.stderr)

    report = {"model": manifest["model"], "revision": manifest["revision"],
              "precision": "F32", "reduction_precision": "F64", "backend": "naive_cpu",
              "reference": "Hugging Face eager CPU F64 from unchanged F32 checkpoint, no KV cache",
              "fp32_policy": "Original five short cases required; 64-token case supplementary and fully reported",
              "torch": torch.__version__, "transformers": transformers.__version__, "reference_threads": 1,
              "atol": ATOL, "rtol": RTOL, "tokenizer_cases": len(cases), "logit_cases": results,
              "total_compared_logits": sum(item["compared_logits"] for item in results),
              "max_abs_error": max(item["max_abs_error"] for item in results),
              "generation": generation, "passed": True}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
        values = [item["max_tolerance_fraction"] for item in results]
        ax.bar([f"Case {item['case']}\n{item['tokens']} tokens" for item in results], values, color="#286eac")
        ax.axhline(1, color="#b63838", linestyle="--", label="Acceptance boundary")
        ax.set(ylabel="Maximum error / allowed error", ylim=(0, max(1.15, max(values) * 1.1)),
               title="GPT-2 F32 storage / F64 reductions vs HF F64\nAllowed error: 0.001 + 0.0001 × |reference|")
        ax.legend(); ax.spines[["top", "right"]].set_visible(False)
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plot, dpi=160)
        plt.close(fig)
    print(f"PASS: {report['total_compared_logits']} logits match HF F64; original short HF F32 checks and both greedy references pass", flush=True)


if __name__ == "__main__":
    main()
