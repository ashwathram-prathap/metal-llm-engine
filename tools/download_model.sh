#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
destination="${1:-models/gpt2}"
manifest="${2:-tools/gpt2-manifest.json}"
mkdir -p "$destination"
# A failed download never replaces an existing file. All artifacts, including
# the model card and upstream license, are pinned and checked before use.
while IFS=$'\t' read -r name expected url; do
  target="$destination/$name"
  if [[ -f "$target" ]] && [[ "$(shasum -a 256 "$target" | cut -d ' ' -f 1)" == "$expected" ]]; then
    printf 'Verified %s\n' "$name"
    continue
  fi
  temporary="$(mktemp "$destination/.download.XXXXXX")"
  trap 'rm -f "$temporary"' EXIT
  curl -q --fail --location --retry 3 --silent --show-error "$url" -o "$temporary"
  actual="$(shasum -a 256 "$temporary" | cut -d ' ' -f 1)"
  if [[ "$actual" != "$expected" ]]; then
    printf 'Checksum mismatch: %s\n' "$name" >&2
    exit 1
  fi
  mv "$temporary" "$target"
  trap - EXIT
  printf 'Downloaded and verified %s\n' "$name"
done < <(ruby -rjson -e '
  j = JSON.parse(File.read(ARGV.fetch(0)))
  base = "https://huggingface.co/#{j.fetch("model")}/resolve/#{j.fetch("revision")}"
  j.fetch("files").each { |name, sha| puts [name, sha, "#{base}/#{name}"].join("\t") }
  puts ["LICENSE", j.fetch("license_sha256"), j.fetch("license_url")].join("\t") if j.key?("license_url")
' "$manifest")
