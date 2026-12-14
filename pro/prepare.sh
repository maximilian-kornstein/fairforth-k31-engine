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
"${CXX:-g++}" -O3 -march=native -std=c++17 -fopenmp -I"$src/src" -I"$src/ggml/src/ggml-cuda" pro/encode.cpp -o .pro/encode
cp "$src/ggml/src/ggml-cuda/f5t-tvm10-tables.h" .pro/tables.h
echo "Built .pro/encode for this CPU. See pro/README.md for a 142.5 MB pilot."
