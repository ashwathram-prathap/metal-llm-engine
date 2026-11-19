#!/usr/bin/env bash
# Repository-local OpenSSL Python for the pinned offline reference libraries.
set -euo pipefail
cd "$(dirname "$0")/.."
destination=tools/.bootstrap/python
archive=tools/.bootstrap/cpython-3.12.12-20251014.tar.gz
expected=6ceba34fe78802853a30bde6f303a0a54f71f6ab07a673da34e90c0aa06c786e
url='https://github.com/astral-sh/python-build-standalone/releases/download/20251014/cpython-3.12.12%2B20251014-aarch64-apple-darwin-install_only.tar.gz'
if [[ -x "$destination/bin/python3" ]]; then
  "$destination/bin/python3" -c 'import ssl,sys; assert sys.version_info[:3] == (3,12,12); assert ssl.OPENSSL_VERSION.startswith("OpenSSL ")'
  exit 0
fi
[[ "$(uname -m)" == arm64 ]] || { printf 'Select REFERENCE_PYTHON on non-arm64 hosts.\n' >&2; exit 1; }
mkdir -p tools/.bootstrap
if [[ ! -f "$archive" || "$(shasum -a 256 "$archive" | cut -d ' ' -f 1)" != "$expected" ]]; then
  curl -q --fail --location --retry 3 --silent --show-error "$url" -o "$archive.partial"
  [[ "$(shasum -a 256 "$archive.partial" | cut -d ' ' -f 1)" == "$expected" ]] || { printf 'Python archive checksum mismatch\n' >&2; exit 1; }
  mv "$archive.partial" "$archive"
fi
tar -xzf "$archive" -C tools/.bootstrap
"$destination/bin/python3" -c 'import ssl,sys; assert sys.version_info[:3] == (3,12,12); assert ssl.OPENSSL_VERSION.startswith("OpenSSL "); print(sys.version); print(ssl.OPENSSL_VERSION)'
