#!/usr/bin/env bash
# Small Linux CPU build. No CUDA toolkit or model download.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .pro
src=$(mktemp -d "$PWD/.pro/headers.XXXXXXXX")
trap 'rm -rf "$src"' EXIT
git init -q "$src"
git -C "$src" apply --whitespace=nowarn --include=src/llama-f5vb-bank.h \
    --include=ggml/src/ggml-cuda/f5t-tvm10-tables.h "$PWD/k31-engine.patch"
build_encoder() {
    "${CXX:-g++}" -O3 -march=native -std=c++17 -fopenmp -I"$src/src" -I"$src/ggml/src/ggml-cuda" pro/encode.cpp "$@"
}
case "${1:-}" in
    --refine)
        build_encoder -DFAIRFORTH_REFINE -o .pro/refine
        build_encoder -DFAIRFORTH_REFINE -DFAIRFORTH_REFERENCE -o .pro/refine-reference
        ;;
    "") ;;
    *) echo "Usage: ./pro/prepare.sh [--refine]" >&2; exit 2 ;;
esac
build_encoder -o .pro/encode
build_encoder -DFAIRFORTH_REFERENCE -o .pro/encode-reference
cp "$src/ggml/src/ggml-cuda/f5t-tvm10-tables.h" .pro/tables.h
echo "Built .pro/encode for this CPU. See pro/README.md for the sample tests."
