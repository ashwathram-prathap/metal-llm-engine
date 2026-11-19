#!/usr/bin/env python3
"""HF layers in F32, loaded one at a time so the 7B oracle fits in 24 GB.

Packed weights are independently decoded with NumPy. Quantization quality is
measured separately by perplexity; this checks inference on those exact weights.
"""
import argparse
import gc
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
from safetensors import safe_open
from transformers import Qwen2Config
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer, Qwen2RMSNorm, Qwen2RotaryEmbedding

ATOL, RTOL = 1e-3, 1e-4


def decode(raw, columns=None):
    if raw.dtype != torch.uint8:
        return raw.float()
    # Every block is [binary16 scale (2 bytes), 16 low/high nibble pairs].
    b = raw.numpy()
    scale = b[..., :2].copy().view("<f2").astype(np.float32)
    nibble = b[..., 2:]
    codes = np.concatenate((nibble & 15, nibble >> 4), axis=-1).astype(np.int8) - 8
    result = (codes.astype(np.float32) * scale).reshape(b.shape[0], -1)
    return torch.from_numpy(result[:, :columns].copy())


def hf_logits(directory, ids):
    config = Qwen2Config.from_pretrained(directory, local_files_only=True)
    config._attn_implementation = "eager"
    with safe_open(directory / "model.safetensors", framework="pt", device="cpu") as weights:
        metadata = weights.metadata() or {}
        columns = json.loads(metadata.get("llm_engine_q4_columns", "{}"))

        def tensor(name):
            return decode(weights.get_tensor(name), columns.get(name))

        # Select rows before decoding the potentially multi-GB embedding.
        raw_embedding = weights.get_tensor("model.embed_tokens.weight")[ids]
        hidden = decode(raw_embedding, columns.get("model.embed_tokens.weight")).unsqueeze(0)
        del raw_embedding
        positions = torch.arange(len(ids)).unsqueeze(0)
        rotary = Qwen2RotaryEmbedding(config)
        position_embeddings = rotary(hidden, positions)
        mask = torch.full((len(ids), len(ids)), torch.finfo(torch.float32).min).triu(1)[None, None]
        for i in range(config.num_hidden_layers):
            with torch.device("meta"):
                layer = Qwen2DecoderLayer(config, i)
            prefix = f"model.layers.{i}."
            state = {key[len(prefix):]: tensor(key) for key in weights.keys() if key.startswith(prefix)}
            layer.load_state_dict(state, assign=True, strict=True)
            layer.eval()
            hidden = layer(hidden, attention_mask=mask, position_embeddings=position_embeddings)[0]
            del state, layer
        norm = Qwen2RMSNorm(config.hidden_size, config.rms_norm_eps)
        norm.load_state_dict({"weight": tensor("model.norm.weight")}, assign=True)
        hidden = norm(hidden)
        head = "model.embed_tokens.weight" if config.tie_word_embeddings else "lm_head.weight"
        # Chunk output rows to bound the independent oracle's memory use too.
        raw = weights.get_tensor(head)
        result = []
        for start in range(0, config.vocab_size, 4096):
            weight = decode(raw[start:start+4096], columns.get(head))
            result.append(torch.nn.functional.linear(hidden, weight))
        return torch.cat(result, -1)[0].numpy().copy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--evaluate", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    manifest = json.loads(args.manifest.read_text())
    quant = json.loads((args.model / "quantization.json").read_text())
    report = {"passed": False, "model": manifest["model"], "revision": manifest["revision"],
              "format": quant["format"], "atol": ATOL, "rtol": RTOL,
              "reference": "transformers 4.53.3 Qwen2 eager layers, CPU F32, independent NumPy dequantization",
              "cases": [], "quantization": quant}
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        args.output.write_text(json.dumps(report, indent=2) + "\n")

    def compare(name, got, expected, ids):
        if got.shape != expected.shape:
            raise AssertionError(f"shape mismatch: {got.shape} vs {expected.shape}")
        diff = np.abs(got.astype(np.float64) - expected)
        bound = ATOL + RTOL * np.abs(expected)
        item = {"name": name, "tokens": len(ids), "ids": ids, "values": int(got.size),
                "max_abs_error": float(diff.max()), "max_tolerance_fraction": float((diff/bound).max()),
                "violations": int(np.count_nonzero(~np.isfinite(got) | (diff > bound))),
                "argmax_mismatches": int(np.count_nonzero(got.argmax(-1) != expected.argmax(-1)))}
        report["cases"].append(item); save()
        assert item["violations"] == 0 and item["argmax_mismatches"] == 0, item

    try:
        ids = json.loads(Path("bench/results/milestone3/qwen-short-prompt.json").read_text())[:17]
        with torch.inference_mode():
            expected = hf_logits(args.model, ids)
        gc.collect()
        with tempfile.TemporaryDirectory(prefix="packed-reference-") as tmp:
            tmp = Path(tmp)

            def run(backend, tokens, chunk):
                inp, out = tmp / "ids.json", tmp / "logits.bin"
                inp.write_text(json.dumps(tokens))
                subprocess.run([str(args.engine), "logits", "--model", str(args.model), "--backend", backend,
                                "--ids", str(inp), "--all", "true", "--cache", "true", "--chunk-size", str(chunk),
                                "--output", str(out)], check=True, capture_output=True, text=True)
                return np.fromfile(out, dtype="<f4").reshape(len(tokens), -1)

            # Three cached tokens check the big CPU path without an unnecessary
            # 30 GB F32 expansion. The original F32 suite still covers long cases.
            cpu_ids = ids[:3]
            cpu = run("cpu", cpu_ids, 1)
            compare("cpu-cached-vs-hf", cpu, expected[:3], cpu_ids)
            if not args.cpu_only:
                for chunk in (17, 5, 1):
                    got = run("metal", ids, chunk)
                    compare(f"metal-chunk-{chunk}-vs-hf", got, expected, ids)
                    compare(f"metal-chunk-{chunk}-vs-cpu", got[:3], cpu, cpu_ids)
                if args.evaluate:
                    windows = tmp / "windows.json"
                    windows.write_text(json.dumps([ids]))
                    actual = json.loads(subprocess.run([str(args.evaluate), "ppl", "--model", str(args.model),
                        "--ids", str(windows)], check=True, capture_output=True, text=True).stdout)
                    rows = expected[:-1].astype(np.float64)
                    maximum = rows.max(-1)
                    nll = np.sum(maximum + np.log(np.exp(rows-maximum[:, None]).sum(-1)) - rows[np.arange(len(ids)-1), ids[1:]])
                    report["perplexity_metric_check"] = {"targets": actual["targets"], "engine_nll": actual["nll"],
                        "hf_nll": float(nll), "nll_atol": ATOL * (len(ids)-1)}
                    assert actual["targets"] == len(ids)-1
                    assert abs(actual["nll"] - nll) <= ATOL * (len(ids)-1)
        report["passed"] = True
    finally:
        save()


if __name__ == "__main__":
    main()
