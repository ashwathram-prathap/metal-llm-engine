#!/usr/bin/env python3
"""Make the pinned converter's token metadata agree with its own runtime.

llama.cpp unconditionally reclassifies the ordinary '</s>' spelling as CONTROL
and otherwise emits a warning at load. Record that exact baseline-only metadata
normalization up front; never alter weights, token strings, merges or engine files.
Every benchmark still checks the full input token-ID sequence.
"""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent / ".bootstrap/llama.cpp/gguf-py"))
import gguf

parser = argparse.ArgumentParser()
parser.add_argument("gguf", type=Path)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
reader = gguf.GGUFReader(args.gguf, mode="r+")
index = 128247
tokens = reader.fields["tokenizer.ggml.tokens"]
types = reader.fields["tokenizer.ggml.token_type"]
assert tokens.contents(index) == "</s>", "pinned Qwen vocabulary changed"
part = types.parts[types.data[index]]
before = int(part[0])
assert before in (1,3), "unexpected token type"
part[0] = 3
reader.data.flush()
sidecar = args.gguf.with_suffix(".token-metadata.json")
report = {"file": str(args.gguf), "token_id": index, "token_text": "</s>", "source_type": before, "runtime_type": 3,
          "changed": before != 3, "byte_offset": int(part.ctypes.data-reader.data.ctypes.data), "bytes": int(part.nbytes),
          "reason": "Match pinned llama.cpp's control-looking-token reclassification before load; source HF tokenizer remains unchanged.",
          "weights_strings_merges_unchanged": True,
          "scope": "baseline-only compatibility metadata; benchmark prompt IDs independently required to match"}
if before == 3 and sidecar.exists():
    report = json.loads(sidecar.read_text())
else:
    sidecar.write_text(json.dumps(report,indent=2)+"\n")
args.output.write_text(json.dumps(report,indent=2)+"\n")
