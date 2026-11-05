#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Apple's bundled Python is supported; REFERENCE_PYTHON can select Python 3.9–3.12.
reference_python="${REFERENCE_PYTHON:-/usr/bin/python3}"
"$reference_python" -c 'import sys; assert (3, 9) <= sys.version_info[:2] <= (3, 12), "Use Python 3.9 through 3.12 for these pinned wheels"'
export PIP_CACHE_DIR="$PWD/.cache/pip"
"$reference_python" -m venv .venv
.venv/bin/python -m pip install --disable-pip-version-check pip==25.1.1
.venv/bin/python -m pip install --disable-pip-version-check -r tools/requirements.txt -c tools/requirements.lock
.venv/bin/python -m pip check
