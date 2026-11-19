#!/usr/bin/env python3
"""Reference-only byte comparison: engine packed safetensors vs baseline GGUF."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent / ".bootstrap/llama.cpp/gguf-py"))
import gguf
import numpy as np
from safetensors import safe_open

parser = argparse.ArgumentParser()
parser.add_argument("--model", type=Path, required=True)
parser.add_argument("--gguf", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
config = json.loads((args.model / "config.json").read_text())
quant = json.loads((args.model / "quantization.json").read_text())
mapping = gguf.get_tensor_name_map(gguf.MODEL_ARCH.QWEN2, config["num_hidden_layers"])
reader = gguf.GGUFReader(str(args.gguf))
tensors = {t.name: t for t in reader.tensors}
report = {"all_payloads_byte_identical": True, "format_policy_matched": True,
          "engine": str(args.model), "baseline": str(args.gguf), "quantization": quant, "tensors": []}
with safe_open(args.model / "model.safetensors", framework="np") as weights:
    for name in weights.keys():
        mapped = mapping.get_name(name, try_suffixes=(".weight", ".bias"))
        target = tensors.pop(mapped)
        raw = weights.get_tensor(name)
        actual = raw.view(np.uint8).ravel()
        other = target.data.view(np.uint8).ravel()
        expected_type = "Q4_0" if raw.dtype == np.uint8 else ("F16" if raw.dtype == np.float16 else "F32")
        policy = target.tensor_type.name == expected_type
        report["format_policy_matched"] &= policy
        unequal = 0
        first, second = hashlib.sha256(), hashlib.sha256()
        if actual.size != other.size:
            raise AssertionError(f"tensor size mismatch for {name}")
        for i in range(0, actual.size, 1024*1024):
            a, b = actual[i:i+1024*1024], other[i:i+1024*1024]
            first.update(a); second.update(b)
            unequal += int(np.count_nonzero(a != b))
        report["all_payloads_byte_identical"] &= unequal == 0
        report["tensors"].append({"name": name, "gguf_name": mapped, "engine_type": expected_type,
            "gguf_type": target.tensor_type.name, "bytes": int(actual.size), "differing_bytes": unequal,
            "engine_sha256": first.hexdigest(), "gguf_sha256": second.hexdigest()})
if tensors:
    raise AssertionError(f"unmatched baseline tensors: {list(tensors)}")
args.output.write_text(json.dumps(report, indent=2) + "\n")
if not report["format_policy_matched"]:
    raise AssertionError("baseline quantization policy mismatch")
print(json.dumps({k: v for k, v in report.items() if k not in ("tensors", "quantization")}))
