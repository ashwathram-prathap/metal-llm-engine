#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p tools/.bootstrap .cache/tmp
export TMPDIR="$PWD/.cache/tmp/" PIP_CACHE_DIR="$PWD/.cache/pip" PIP_CONFIG_FILE=/dev/null
revision=b1b770d90d94cad9e9ea5b993bdbc383a522fb28
archive=tools/.bootstrap/llama.cpp-b1b770d.tar.gz
sha=ae8556670b17c25931cd39eb7c95617650eaf6091bbcff206750583ddde1acb4
if [[ ! -f "$archive" ]]; then
  curl -q -fL --retry 3 "https://github.com/ggml-org/llama.cpp/archive/$revision.tar.gz" -o "$archive"
fi
printf '%s  %s\n' "$sha" "$archive" | shasum -a 256 -c -
if [[ ! -f tools/.bootstrap/llama.cpp/convert_hf_to_gguf.py ]]; then
  mkdir -p tools/.bootstrap/llama.cpp
  tar -xzf "$archive" --strip-components=1 -C tools/.bootstrap/llama.cpp
fi
# Qwen conversion uses the existing pinned Torch/Transformers environment.
# These two imports are additional converter dependencies, not engine dependencies.
.venv/bin/python -m pip install --disable-pip-version-check --index-url https://pypi.org/simple sentencepiece==0.2.1 protobuf==4.25.8
.venv/bin/python -m pip check
