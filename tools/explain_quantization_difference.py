#!/usr/bin/env python3
"""Diagnose a reference-format difference without changing any inference bound."""
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent / ".bootstrap/llama.cpp/gguf-py"))
import gguf
import numpy as np
from safetensors import safe_open

root = Path("models/qwen2.5-7b-instruct")
name = "model.embed_tokens.weight"
reader = gguf.GGUFReader("models/gguf/qwen2.5-7b-q4_0.gguf")
target = next(t for t in reader.tensors if t.name == "token_embd.weight").data.view(np.uint8).reshape(-1,112,18)
with safe_open(str(root)+"-q4_0-direct-bf16/model.safetensors",framework="np") as packed:
    actual = packed.get_tensor(name)
    differences = np.flatnonzero(np.any(actual != target,axis=2))
    index = json.loads((root/"model.safetensors.index.json").read_text())["weight_map"][name]
    with safe_open(root/index,framework="pt") as source, safe_open(str(root)+"-f16/model.safetensors",framework="np") as full:
        records = []
        for block in differences[:8]:
            row, group = divmod(int(block),112)
            raw = source.get_slice(name)[row:row+1,group*32:(group+1)*32].float().numpy()[0]
            half = full.get_slice(name)[row:row+1,group*32:(group+1)*32].astype(np.float32)[0]
            records.append({"row":row,"group":group,"source":raw.tolist(),"f16":half.tolist(),
                            "engine_block":actual[row,group].tolist(),"llama_block":target[row,group].tolist()})
        print(json.dumps({"differing_groups":int(differences.size),"sample_groups":records},indent=2))
