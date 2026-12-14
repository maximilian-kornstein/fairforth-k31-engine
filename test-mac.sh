#!/usr/bin/env bash
# Portable entry point used by the arm64 preview artifact.
set -euo pipefail
cd "$(dirname "$0")"
bin=${FAIRFORTH_BIN:-$PWD/bin}
[[ -x "$bin/fairforth-probe" ]] || { echo 'Build with ./build-mac.sh or use the arm64 preview artifact.' >&2; exit 1; }
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
source tests/mac/samples.sh
"$bin/fairforth-probe" "$cache"
