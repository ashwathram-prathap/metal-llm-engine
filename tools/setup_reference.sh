#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .cache/tmp
export TMPDIR="$PWD/.cache/tmp/"
export PIP_CONFIG_FILE=/dev/null
# urllib3 2 requires OpenSSL; Apple's bundled LibreSSL Python emits a warning.
# Keep the compatible runtime in the repository instead of downgrading urllib3
# or suppressing warnings. REFERENCE_PYTHON may select another OpenSSL build.
if [[ -z "${REFERENCE_PYTHON:-}" ]]; then bash tools/bootstrap_python.sh; fi
reference_python="${REFERENCE_PYTHON:-tools/.bootstrap/python/bin/python3}"
"$reference_python" -c 'import sys; assert (3, 9) <= sys.version_info[:2] <= (3, 12), "Use Python 3.9 through 3.12 for these pinned wheels"'
"$reference_python" -c 'import ssl; assert ssl.OPENSSL_VERSION.startswith("OpenSSL ") and ssl.OPENSSL_VERSION_INFO >= (1,1,1), "Reference libraries require OpenSSL 1.1.1 or newer"'
export PIP_CACHE_DIR="$PWD/.cache/pip"
"$reference_python" -m venv .venv
.venv/bin/python -m pip install --disable-pip-version-check pip==25.1.1
.venv/bin/python -m pip install --disable-pip-version-check -r tools/requirements.txt -c tools/requirements.lock
.venv/bin/python -m pip check
