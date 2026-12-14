#!/usr/bin/env bash
# Local developer test, independent of build.sh and the full weights.
set -euo pipefail
cd "$(dirname "$0")/../.."
root=$PWD
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
rev=7fce5439fe451cd48340b112ec37d2befe02c776
src=${LLAMA_SRC:-$tmp/src}
if [[ -z ${LLAMA_SRC:-} ]]; then
    git init -q "$src"
    git -C "$src" apply --whitespace=nowarn --include=src/llama-f5vb-bank.h \
        --include=ggml/src/ggml-cuda/f5t-tvm10-tables.h \
        --include=ggml/src/ggml-metal/kernels/f5t.metal "$root/k31-engine.patch"
else
    [[ $(git -C "$src" rev-parse HEAD) == "$rev" ]] || { echo "Wrong llama.cpp revision" >&2; exit 1; }
fi
# Extract only the two wire structs, seed reader and scalar dot product.
sed -n '/^struct f5t_header {/,/^};/p; /^struct f5t_section {/,/^};/p; /^static inline uint f5t_seed(/,/^kernel void kernel_f5t_product(/{ /^kernel void kernel_f5t_product(/!p; }' \
    "$src/ggml/src/ggml-metal/kernels/f5t.metal" > "$tmp/dot.inc"
flags=(-I"$tmp" -std=c++17 -O2 -I"$src/src" -I"$src/ggml/src/ggml-cuda")
if [[ $(uname -s) == Darwin ]]; then
    flags+=(-x objective-c++ -fobjc-arc -framework Metal -framework Foundation)
fi
libs=()
if [[ -n ${GGML_BIN:-} ]]; then
    flags+=(-DTEST_GGML -I"$src/ggml/include")
    libs+=(-L"$GGML_BIN" "-Wl,-rpath,${PROBE_RPATH:-$GGML_BIN}" -lggml -lggml-base)
fi
"${CXX:-c++}" "${flags[@]}" tests/mac/probe.cpp ${libs[@]+"${libs[@]}"} -o "$tmp/probe"
if [[ -n ${PROBE_OUT:-} ]]; then
    cp "$tmp/probe" "$PROBE_OUT"
    exit 0
fi
source tests/mac/samples.sh
"$tmp/probe" "$cache"
