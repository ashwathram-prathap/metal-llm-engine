#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -x .venv/bin/python ]]; then bash tools/setup_reference.sh; fi
.venv/bin/python -m pip check
bash tools/download_model.sh
cmake --workflow --preset verify
cmake --workflow --preset build-sanitize
