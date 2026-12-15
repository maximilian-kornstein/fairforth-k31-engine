#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
pin=ca09e073df9866eed711ddaa029a3d1dd7ca34d0
out=$PWD/.pro/stock
mkdir -p "$out"
src=${STOCK_SRC:-$out/llama.cpp}
build=${STOCK_BUILD:-$out/build}
if [[ ! -d "$src" ]]; then
    git init -q "$src"
    git -C "$src" fetch --depth=1 https://github.com/ggml-org/llama.cpp.git "$pin"
    git -C "$src" checkout -q --detach FETCH_HEAD
fi
[[ "$(git -C "$src" rev-parse HEAD)" == "$pin" ]] && git -C "$src" diff --quiet HEAD || {
    echo "Expected clean upstream llama.cpp at $pin" >&2
    exit 1
}
if [[ -z "${STOCK_BUILD:-}" ]]; then
    cmake -S "$src" -B "$build" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
        -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_TOOLS=OFF -DGGML_CUDA=OFF -DGGML_METAL=OFF
    cmake --build "$build" --target llama -j "${JOBS:-4}"
fi
tmp=$(mktemp -d "$out/headers.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
git init -q "$tmp"
git -C "$tmp" apply --whitespace=nowarn --include=src/llama-f5vb-bank.h \
    --include=ggml/src/ggml-cuda/f5t-tvm10-tables.h "$PWD/k31-engine.patch"
cp "$tmp/ggml/src/ggml-cuda/f5t-tvm10-tables.h" "$out/tables.h"
flags=(-O3 -std=c++17 -I"$src/ggml/include" -I"$src/include" -L"$build/bin" "-Wl,-rpath,$(cd "$build/bin" && pwd)")
"${CXX:-c++}" "${flags[@]}" -I"$tmp/src" -I"$out" -shared -fPIC compat/stock/convert.cpp -lggml-base -o "$out/convert.so"
"${CXX:-c++}" "${flags[@]}" compat/stock/probe.cpp -lllama -o "$out/probe"
"${CXX:-c++}" "${flags[@]}" -shared -fPIC compat/stock/routed.cpp -lggml-cpu -lggml-base -o "$out/routed.so"
